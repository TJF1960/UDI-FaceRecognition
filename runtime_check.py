"""Startup preflight, credential redaction and controller-driver registration for Face Recognition.

Hand-maintained (not tool-generated) and deliberately light: it imports only udi_interface and the standard
library, so it can run BEFORE the heavy recognition stack (numpy / Pillow / OpenCV) is imported by face_engine.py.
A native module that dies on import (wrong CPU, wrong library version) would take the whole plugin process down;
probing each module and each native bridge in a throw-away subprocess first turns that into a readable notice.

Self-repair at every start: the two native bridges in bin/ only load while the system ONNX Runtime matches the
version they were built against, so ensure_bridges() load-tests them and rebuilds the ones that fail (no root
needed). What needs root -- OS packages -- can never be installed by the plugin's own account, so those cases end
in a notice directing the user to UDI-managed updates.
"""
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.request

import udi_interface

LOGGER = udi_interface.LOGGER
PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))

# Extra controller drivers (the generated Controller only declares ST). Must match profile.json's controller
# nodedef: (driver id, uom, display name).
CTL_DRIVERS = [
    ("CAM_COUNT", 56, "Cameras Configured"),
    ("PEOPLE_COUNT", 56, "People Configured"),
    ("QUEUE_DEPTH", 56, "Recognition Queue"),
    ("LAST_PROC_MS", 42, "Last Process ms"),
    ("UNKNOWN_EVT", 25, "Unknown Event"),
    ("LAST_CAMERA", 56, "Last Camera"),
    ("LAST_SLOT", 56, "Last Person Slot"),
]

ORT_LIB = "/usr/local/lib/libonnxruntime.so"
# Everything the detector (YuNet) and recognizer (SFace) need at run time. All are required: there is no fallback
# detector any more, so a missing piece means no recognition at all.
RUNTIME_FILES = [
    (ORT_LIB, "ONNX Runtime library"),
    (os.path.join(PLUGIN_DIR, "bin", "libyunet_ort.so"), "YuNet native bridge"),
    (os.path.join(PLUGIN_DIR, "bin", "libsface_ort.so"), "SFace native bridge"),
    (os.path.join(PLUGIN_DIR, "data", "face_detection_yunet_2023mar.onnx"), "YuNet model"),
    (os.path.join(PLUGIN_DIR, "data", "face_recognition_sface_2021dec.onnx"), "SFace model"),
]

ORT_MIN_VERSION = (1, 26)   # the bundled native bridges are built against ONNX Runtime API 26

# FreeBSD names its Python packages per interpreter version (py312-numpy on a 3.12 eisy). Taken from the running
# interpreter so the hints below stay right when the eisy's Python moves on.
PY_TAG = "py%d%d" % sys.version_info[:2]

ORT_HEADER = "/usr/local/include/onnxruntime/onnxruntime_cxx_api.h"
BUILD_TIMEOUT_S = 600
# The two native bridges link against the system ONNX Runtime and only load while its version matches the one they
# were built against (an ONNX Runtime upgrade breaks them with "version VERS_x.y.z required ... not found"). The
# build scripts in tools/ are the single source of truth for how to build them.
BRIDGES = [
    {
        "label": "YuNet native bridge",
        "lib": os.path.join(PLUGIN_DIR, "bin", "libyunet_ort.so"),
        "source": os.path.join(PLUGIN_DIR, "native", "yunet_ort.cpp"),
        "script": os.path.join(PLUGIN_DIR, "tools", "build_yunet_ort_freebsd.sh"),
    },
    {
        "label": "SFace native bridge",
        "lib": os.path.join(PLUGIN_DIR, "bin", "libsface_ort.so"),
        "source": os.path.join(PLUGIN_DIR, "native", "sface_ort.cpp"),
        "script": os.path.join(PLUGIN_DIR, "tools", "build_sface_ort_freebsd.sh"),
    },
]


def ort_version(path=None):
    """(major, minor, patch) read from the real library file name (libonnxruntime.so.1.26.0), or None if it cannot be told."""
    real = os.path.realpath(path or ORT_LIB)
    m = re.search(r"\.so\.(\d+)\.(\d+)(?:\.(\d+))?$", os.path.basename(real))
    return tuple(int(x or 0) for x in m.groups()) if m else None


def ort_version_problem(path=None):
    """A sentence when the installed ONNX Runtime is older than the bridges need, else None (also None when unknown)."""
    v = ort_version(path)
    if v and v[:2] < ORT_MIN_VERSION:
        return "ONNX Runtime %d.%d.%d is older than %d.%d, which the bundled native bridges need" % (v + ORT_MIN_VERSION)
    return None


# Models fetched (and verified) automatically when absent -- plain HTTPS download, no root needed.
MODELS = [
    {
        "path": os.path.join(PLUGIN_DIR, "data", "face_recognition_sface_2021dec.onnx"),
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "label": "SFace model",
    },
    {
        "path": os.path.join(PLUGIN_DIR, "data", "face_detection_yunet_2023mar.onnx"),
        "url": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx?download=true",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "label": "YuNet model",
    },
]

REQUIRED_MODULES = [
    ("numpy", "NumPy / %s-numpy" % PY_TAG),
    ("PIL", "Pillow / %s-pillow" % PY_TAG),
    ("cv2", "OpenCV / %s-opencv-python-headless" % PY_TAG),
]

# --------------------------------------------------------------------------- credential redaction
_CREDENTIAL_PATTERNS = [
    re.compile(r'("camera_\d+_password"\s*:\s*")[^"]*(")', re.I),
    re.compile(r'("camera_\d+_user"\s*:\s*")[^"]*(")', re.I),
    re.compile(r'(?i)(rtsps?://)([^/@\s:]+)(?::[^@/\s]*)?@'),
    # configuration-form entries: "password": "..." / 'password': '...' (also with backslash-escaped quotes, as it
    # appears when PG3's JSON text is itself printed inside a log line). Lazy up to the quote that ends the value.
    re.compile(r'(\\?["\']password\\?["\']\s*:\s*\\?["\'])(.*?)(\\?["\'])(?=\s*[,}\]])', re.I),
    re.compile(r'(\\?["\']user\\?["\']\s*:\s*\\?["\'])(.*?)(\\?["\'])(?=\s*[,}\]])', re.I),
]


def _redact_text(value):
    text = str(value)
    text = _CREDENTIAL_PATTERNS[0].sub(r'\1***\2', text)
    text = _CREDENTIAL_PATTERNS[1].sub(r'\1***\2', text)
    text = _CREDENTIAL_PATTERNS[2].sub(r'\1***:***@', text)
    text = _CREDENTIAL_PATTERNS[3].sub(r'\1***\3', text)
    text = _CREDENTIAL_PATTERNS[4].sub(r'\1***\3', text)
    return text


def _sanitize_arg(value):
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        out = {}
        for key, val in value.items():
            if re.fullmatch(r'(?:camera_\d+_)?(?:password|user)', str(key), re.I):
                out[key] = "***"
            else:
                out[key] = _sanitize_arg(val)
        return out
    if isinstance(value, list):
        return [_sanitize_arg(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_arg(v) for v in value)
    return value


class CredentialRedactionFilter(logging.Filter):
    def filter(self, record):
        try:
            if isinstance(record.msg, str):
                record.msg = _redact_text(record.msg)
            if record.args:
                if isinstance(record.args, tuple):
                    record.args = tuple(_sanitize_arg(v) for v in record.args)
                elif isinstance(record.args, dict):
                    record.args = {k: _sanitize_arg(v) for k, v in record.args.items()}
                else:
                    record.args = _sanitize_arg(record.args)
        except Exception:
            pass
        return True


_redaction_installed = False


def install_redaction():
    """Attach the redaction filter to every udi_interface logger and handler (idempotent)."""
    global _redaction_installed
    if _redaction_installed:
        return
    filt = CredentialRedactionFilter()
    seen = set()
    loggers = [logging.getLogger(), logging.getLogger("udi_interface"), LOGGER]
    for name, obj in logging.root.manager.loggerDict.items():
        if str(name).startswith("udi_interface") and isinstance(obj, logging.Logger):
            loggers.append(obj)
    for logger in loggers:
        logger.addFilter(filt)
        for handler in getattr(logger, "handlers", []):
            if id(handler) not in seen:
                handler.addFilter(filt)
                seen.add(id(handler))
    _redaction_installed = True


# --------------------------------------------------------------------------- controller drivers
_DEFAULT_NAMES = {"ST": "Status"}
_DEFAULT_NAMES.update({drv: name for drv, _uom, name in CTL_DRIVERS})


def clean_driver(d):
    """A driver dict PG3 will accept in addnode: numeric value, string name, and no null text.

    After PG3 confirms a node, udi_interface replaces the node's drivers with PG3's copy, in which name and text
    are None -- and PG3 rejects a later addnode carrying those nulls ('expected string, received null').
    """
    try:
        value = float(d.get("value", 0))
        value = int(value) if value == int(value) else value
    except (TypeError, ValueError):
        value = 0
    out = {"driver": d["driver"], "value": value, "uom": d["uom"],
           "name": d.get("name") or _DEFAULT_NAMES.get(d["driver"], d["driver"])}
    if isinstance(d.get("text"), str):
        out["text"] = d["text"]
    return out


def report_controller_drivers(ctl):
    """Publish the controller's drivers EXCEPT ST.

    ST is the connection-status driver (conn_status='ST'): PG3 owns it. Node.reportDrivers() would publish every
    driver with its local value, and the local ST value is always the class default 0, so each call would flip the
    controller back to "Not Connected" until PG3 next changed it.
    """
    for d in ctl.drivers:
        if d["driver"] != "ST":
            ctl.reportDriver(d["driver"], True)


def ensure_controller_drivers(ctl):
    """Add the extra controller drivers once and re-register the controller node with the full list.

    Two PG3 quirks are handled here:
    * Re-registering the node while the generated __init__ registration is still in flight makes PG3 process the
      'use ST for connection status' request before the node row exists (foreign-key error, and the controller then
      shows Not Connected forever). So the connection-status registration is repeated once PG3 confirms the node
      (ADDNODEDONE) -- the node is guaranteed to exist by then.
    * Node.reportDrivers() must never publish ST (see report_controller_drivers).
    """
    if getattr(ctl, "_fr_drivers_ready", False):
        return
    drivers = [clean_driver(d) for d in ctl.drivers]
    for drv, uom, name in CTL_DRIVERS:
        if not any(d["driver"] == drv for d in drivers):
            drivers.append({"driver": drv, "value": 0, "uom": uom, "name": name})
    ctl.drivers = drivers
    ctl._fr_drivers_ready = True
    ctl.reportDrivers = lambda: report_controller_drivers(ctl)

    state = {"done": False}

    def _on_node_added(data=None, *args, **kwargs):
        try:
            address = data.get("address") if isinstance(data, dict) else None
            if address != ctl.address or state["done"]:
                return
            state["done"] = True
            ctl.poly.setController(ctl.address, "ST")
            LOGGER.info("Connection status registered for %s (driver ST) after node confirmation", ctl.address)
        except Exception:
            LOGGER.exception("Could not register the connection-status driver")

    ctl.poly.subscribe(ctl.poly.ADDNODEDONE, _on_node_added)
    ctl.poly.addNode(ctl, conn_status="ST")


# --------------------------------------------------------------------------- dependency preflight
def find_ffmpeg():
    for candidate in (shutil.which("ffmpeg"), "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def probe_import(module):
    """None if `module` imports in a child process, else a short reason."""
    result = subprocess.run(
        [sys.executable, "-c", "import %s" % module],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
    )
    if result.returncode == 0:
        return None
    if result.returncode < 0:
        return "terminated by signal %d (possible CPU-instruction incompatibility)" % -result.returncode
    text = (result.stderr or result.stdout).strip().splitlines()
    return text[-1] if text else "exit %d" % result.returncode


def missing_dependencies():
    missing = []
    for module, label in REQUIRED_MODULES:
        reason = probe_import(module)
        if reason:
            missing.append((label, reason))
    if find_ffmpeg() is None:
        missing.append(("FFmpeg", "ffmpeg executable not found"))
    return missing


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_models(download=None):
    """Download any missing/corrupt model into data/ and verify its SHA-256. Returns a list of problems (empty = ok)."""
    download = download or _download
    problems = []
    for m in MODELS:
        path = m["path"]
        try:
            if os.path.exists(path) and _sha256(path) == m["sha256"]:
                continue
            LOGGER.info("Fetching %s ...", m["label"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".part"
            download(m["url"], tmp)
            actual = _sha256(tmp)
            if actual != m["sha256"]:
                os.remove(tmp)
                raise RuntimeError("checksum mismatch (got %s)" % actual)
            os.replace(tmp, path)
            LOGGER.info("%s installed (%d bytes)", m["label"], os.path.getsize(path))
        except Exception as ex:
            problems.append("%s unavailable (%s)" % (m["label"], ex))
    return problems


def _download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "FaceRecognition-eisy"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)


def bridge_problem(path):
    """None when the native bridge loads against the installed ONNX Runtime, else the dynamic linker's own message.

    Done in a throw-away child process, like probe_import(): nothing stays loaded in the plugin process, so a bridge
    that is rebuilt afterwards is loaded fresh by the engine.
    """
    if not os.path.exists(path):
        return "file missing"
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import ctypes, sys; ctypes.CDLL(sys.argv[1])", path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False, timeout=60,
        )
    except Exception as ex:
        return "could not test it (%s)" % ex
    if result.returncode == 0:
        return None
    if result.returncode < 0:
        return "terminated by signal %d while loading" % -result.returncode
    text = (result.stderr or result.stdout).strip().splitlines()
    return text[-1] if text else "exit %d" % result.returncode


def _build_bridge(bridge):
    """Rebuild one bridge against the installed ONNX Runtime. Returns None on success, else a reason.

    Builds into a temporary file next to the real one and only moves it into place after it loads, so a failed
    build never replaces whatever is there. Needs no root: the plugin's own folder is writable by its own account.
    """
    if not os.path.exists(bridge["script"]) or not os.path.exists(bridge["source"]):
        return "build script or source missing from the plugin folder"
    if not (shutil.which("c++") or shutil.which("clang++")):
        return "no C++ compiler found (needs the FreeBSD base development packages FreeBSD-clibs-dev and FreeBSD-clang-dev)"
    if not os.path.exists(ORT_HEADER):
        return "ONNX Runtime headers not found (%s); the onnxruntime package provides them" % ORT_HEADER
    tmp = bridge["lib"] + ".build"
    try:
        os.makedirs(os.path.dirname(bridge["lib"]), exist_ok=True)
        env = dict(os.environ, OUT=tmp)
        proc = subprocess.run(
            ["sh", bridge["script"]], cwd=PLUGIN_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=BUILD_TIMEOUT_S, check=False,
        )
        if proc.returncode != 0:
            tail = (proc.stdout or "").strip().splitlines()[-3:]
            return "build failed (exit %d): %s" % (proc.returncode, " | ".join(tail))
        reason = bridge_problem(tmp)
        if reason:
            return "rebuilt file still does not load: %s" % reason
        os.chmod(tmp, 0o644)
        os.replace(tmp, bridge["lib"])
        return None
    except Exception as ex:
        return "build could not run (%s)" % ex
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def ensure_bridges():
    """Make every native bridge loadable against the installed ONNX Runtime, rebuilding the ones that are not.

    Returns {label: reason} for each bridge that could not be made to load (empty = all good). When ONNX Runtime
    is absent this does nothing: runtime_problems() already reports that.
    """
    failures = {}
    if not os.path.exists(ORT_LIB):
        return failures
    for bridge in BRIDGES:
        reason = bridge_problem(bridge["lib"])
        if reason is None:
            continue
        LOGGER.warning(
            "%s cannot be used (%s); rebuilding it against the installed ONNX Runtime %s",
            bridge["label"], reason, ".".join(str(x) for x in (ort_version() or ())) or "(version unknown)",
        )
        failed = _build_bridge(bridge)
        if failed is None:
            LOGGER.info("%s rebuilt and loads", bridge["label"])
        else:
            LOGGER.error("%s could not be rebuilt: %s", bridge["label"], failed)
            failures[bridge["label"]] = failed
    return failures


def runtime_problems():
    """Required runtime files that are missing or unusable (fatal: there is no fallback detector/recognizer)."""
    problems = ["%s missing (%s)" % (label, path) for path, label in RUNTIME_FILES if not os.path.exists(path)]
    if os.path.exists(ORT_LIB):
        old = ort_version_problem()
        if old:
            problems.append(old)
        for bridge in BRIDGES:
            if os.path.exists(bridge["lib"]):          # a missing file is already listed above
                reason = bridge_problem(bridge["lib"])
                if reason:
                    problems.append("%s cannot load against the installed ONNX Runtime (%s)" % (bridge["label"], reason))
    return problems


def ensure_runtime(poly):
    """Verify UDI-managed dependencies; repair only plugin-owned files."""
    missing = missing_dependencies()
    problems = ["%s (%s)" % item for item in missing]
    if not os.path.exists(ORT_LIB):
        problems.append("ONNX Runtime library missing (%s)" % ORT_LIB)
    else:
        old = ort_version_problem()
        if old:
            problems.append(old)
    if problems:
        hint = "Install available eISY/UDX updates through eisy-ui, then restart the plugin. Contact UDI if dependencies remain unavailable."
    else:
        build_failures = ensure_bridges()
        model_problems = ensure_models()
        problems = runtime_problems() + model_problems
        problems += ["%s could not be rebuilt: %s" % item for item in build_failures.items()]
        hint = "Restart after resolving the reported files. For native bridge rebuilds, use Configuration > Install Dev. Packages in eisy-ui."
    if problems:
        for problem in problems:
            LOGGER.error("Face Recognition cannot start: %s", problem)
        poly.Notices["deps"] = "Face Recognition cannot start. " + "; ".join(problems) + ". " + hint
        return False
    for key in ("deps", "yunet"):
        try:
            poly.Notices.delete(key)
        except Exception:
            pass
    return True


_launch_lock = threading.Lock()


def when_ready(ctl, launch):
    """Run `launch()` on a background thread once ensure_runtime() passes; never raises into PG3.

    Only the FIRST call per controller does anything. PG3 publishes START every time the controller node is
    confirmed, and ensure_controller_drivers() re-registers that node, so start() can fire twice -- which used to
    create two engines, two camera workers and two FFmpeg streams on the same camera.
    """
    with _launch_lock:
        if getattr(ctl, "_fr_launched", False):
            LOGGER.info("Face Recognition is already starting; ignoring a repeated start request")
            return None
        ctl._fr_launched = True

    def _run():
        try:
            if ensure_runtime(ctl.poly):
                launch()
        except Exception as ex:
            LOGGER.exception("Face Recognition startup failed")
            try:
                ctl.poly.Notices["startup"] = "Startup failed: %s" % _redact_text(ex)
            except Exception:
                pass
    t = threading.Thread(target=_run, name="fr-startup", daemon=True)
    t.start()
    return t

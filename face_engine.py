import html
import io
import json
import os
import queue
import re
import shutil
import subprocess
import select
import threading
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
try:
    import cv2
except Exception:
    cv2 = None
import udi_interface

from camera_node import CameraNode
from person_node import PersonNode
from yunet_ort import NativeYuNet
import config_adapter
from sface_ort import DEFAULT_THRESHOLD, NativeSFace, best_similarity, match_strength

LOGGER = udi_interface.LOGGER
try:
    import version as _version
    VERSION = _version.ud_plugin_version
except Exception:  # pragma: no cover - running outside the generated plugin
    VERSION = "dev"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
# Face samples are SFace embeddings (version 2). The dlib-era data/faces.json (version 1) is incompatible and is
# never read or modified; it only triggers a "re-enroll" notice.
FACES_FILE = DATA_DIR / "faces_sface.json"
LEGACY_FACES_FILE = DATA_DIR / "faces.json"
FACES_MODEL_TAG = "sface_2021dec"
YUNET_MODEL = DATA_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_ORT_BRIDGE = BASE_DIR / "bin" / "libyunet_ort.so"
SFACE_MODEL = DATA_DIR / "face_recognition_sface_2021dec.onnx"
SFACE_BRIDGE = BASE_DIR / "bin" / "libsface_ort.so"
UNKNOWN_DIR = DATA_DIR / "unknown"

DEFAULT_PARAMS = {
    "camera_1_enabled": "false",
    "camera_1_name": "Camera 1",
    "camera_1_type": "rtsp",
    "camera_1_host": "",
    "camera_1_port": "554",
    "camera_1_user": "",
    "camera_1_password": "",
    "camera_1_stream": "stream2",
    "camera_1_go2rtc_stream": "",
    "camera_2_enabled": "false",
    "camera_2_name": "Camera 2",
    "camera_2_type": "rtsp",
    "camera_2_host": "",
    "camera_2_port": "554",
    "camera_2_user": "",
    "camera_2_password": "",
    "camera_2_stream": "stream2",
    "camera_2_go2rtc_stream": "",
    "camera_3_enabled": "false",
    "camera_3_name": "Camera 3",
    "camera_3_type": "rtsp",
    "camera_3_host": "",
    "camera_3_port": "554",
    "camera_3_user": "",
    "camera_3_password": "",
    "camera_3_stream": "stream2",
    "camera_3_go2rtc_stream": "",
    "camera_4_enabled": "false",
    "camera_4_name": "Camera 4",
    "camera_4_type": "rtsp",
    "camera_4_host": "",
    "camera_4_port": "554",
    "camera_4_user": "",
    "camera_4_password": "",
    "camera_4_stream": "stream2",
    "camera_4_go2rtc_stream": "",
    "camera_5_enabled": "false",
    "camera_5_name": "Camera 5",
    "camera_5_type": "rtsp",
    "camera_5_host": "",
    "camera_5_port": "554",
    "camera_5_user": "",
    "camera_5_password": "",
    "camera_5_stream": "stream2",
    "camera_5_go2rtc_stream": "",
    "person_1_name": "",
    "person_2_name": "",
    "person_3_name": "",
    "person_4_name": "",
    "person_5_name": "",
    "person_6_name": "",
    "person_7_name": "",
    "person_8_name": "",
    "person_9_name": "",
    "person_10_name": "",
    "enroll_camera": "1",
    "face_match_threshold": "0.363",
    "yunet_score_threshold": "0.65",
    "yunet_nms_threshold": "0.30",
    "yunet_top_k": "5000",
    "stream_snapshot_fallback_sec": "600",
    "idle_sample_sec": "2.0",
    "active_sample_sec": "0.75",
    "active_window_sec": "8",
    "presence_timeout_sec": "180",
    "arrival_absence_sec": "900",
    "known_event_cooldown_sec": "10",
    "unknown_event_cooldown_sec": "15",
    "event_reset_sec": "5",
    "motion_threshold": "8.0",
    "motion_pixel_threshold": "12.0",
    "motion_changed_pct_threshold": "2.5",
    "motion_diag_log_sec": "2.0",
    "recognize_every_sec": "30",
    "stale_frame_timeout_sec": "15",
    "retain_unknown_snapshots": "false",
    "unknown_retention_days": "3",
    "go2rtc_api": "http://127.0.0.1:1984",
    "go2rtc_binary": "bin/go2rtc",
    "go2rtc_config": "data/go2rtc.yaml",
    "go2rtc_autostart": "false"
}


def _find_ffmpeg():
    for candidate in (shutil.which("ffmpeg"), "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("FFmpeg executable not found")


def _bool(value, default=False):
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _float(value, default):
    try:
        return float(value)
    except Exception:
        return float(default)


def _int(value, default):
    try:
        return int(float(value))
    except Exception:
        return int(default)


# ---- "Last Camera" shown by name -------------------------------------------------------------------------------
# A person's Last Camera is a named value: the driver holds the camera's slot number (0 = none yet, 1..5) and the
# editor FR_CAMERA holds the names IoX shows for those numbers. The names are the customer's own camera names, so the
# editor is re-published from the live configuration (eisy-ui drops setDriver(text=...), so text cannot carry them).
CAMERA_NAMES_EDITOR = "FR_CAMERA"
CAMERA_NAME_MAX = 32

# 0.9.1 -- live status that must NOT survive a restart or reboot. IoX (and udi_interface, which reloads each node's saved
# values when the node object is created) remember the last value of every property, so without this a person who was
# Present/Detected when the plugin stopped still shows Present/Detected after it starts, although nothing has been seen.
# At start these are set to 0 and only live detections/motion move them afterwards.
# LAST_SEEN (Last Seen) and LAST_CAM_NAME (Last Camera) are reset too: 0 = never seen / None, until the first live sighting.
# Deliberately NOT reset: ENROLL_COUNT (computed from the saved samples).
PERSON_RESET_DRIVERS = ("ST", "DETECT_EVT", "ARRIVAL_EVT", "MATCH_PCT", "FACE_SIM", "LAST_SEEN", "LAST_CAM_NAME")
CAMERA_RESET_DRIVERS = ("ST", "MOTION", "FACE_SEEN", "KNOWN_FACES", "UNKNOWN_FACES", "FACE_COUNT", "LAST_SLOT",
                        "MATCH_PCT", "PROC_MS", "MOTION_NOFACE", "UNKNOWN_EVT", "FAILURES", "LAST_OK_AGE", "RECONNECT_S")
CONTROLLER_RESET_DRIVERS = ("UNKNOWN_EVT", "LAST_PROC_MS", "LAST_CAMERA", "LAST_SLOT", "QUEUE_DEPTH")
CAMERA_TEXT_GAP_SECS = 1.5     # eisy-ui applies 'set' messages concurrently: keep two updates of one value apart


def camera_names(camera_configs, valid=None):
    """{slot: label} for camera slots 1..5: the configured name, or 'Camera N' when it is blank.

    `valid` (normally poly.getValidName) strips characters IoX rejects, the same rule the camera node's own name gets.
    """
    names = {}
    for idx in range(1, 6):
        cfg = camera_configs.get(idx)
        label = " ".join(str((cfg.name if cfg else "") or "").split())
        if label and valid:
            try:
                label = " ".join(str(valid(label)).split())
            except Exception:
                pass
        names[idx] = label[:CAMERA_NAME_MAX].strip() or f"Camera {idx}"
    return names


def camera_names_editor(names):
    """The FR_CAMERA editor (wire shape): value 0 = None, value N = camera N's name."""
    named = {"0": "None"}
    named.update({str(i): n for i, n in sorted(names.items())})
    return {"id": CAMERA_NAMES_EDITOR,
            "ranges": [{"uom": "25", "subset": ",".join(named), "names": named}]}


@dataclass
class CameraConfig:
    index: int
    enabled: bool
    name: str
    source_type: str
    host: str = ""
    port: int = 554
    user: str = ""
    password: str = ""
    stream: str = "stream2"
    go2rtc_stream: str = ""


@dataclass
class PersonState:
    slot: int
    name: str
    encodings: list = field(default_factory=list)
    last_seen: float = 0.0
    last_camera: int = 0
    last_event: float = 0.0
    last_arrival_event: float = 0.0
    present_since: float = 0.0


class FaceEngine:
    """Camera / face-recognition engine.

    Hand-maintained (not tool-generated). The generated Controller in plugin.py owns the PG3 wiring and
    the controller node; this class holds everything else. It borrows three things from that node:
    setDriver / reportDrivers / address (delegated below), and the shared `poly` handle.
    """

    def __init__(self, ctl):
        self.ctl = ctl
        self.poly = ctl.poly
        self.started = False
        self._reconcile_lock = threading.RLock()
        self.params = {}
        self.configured_cameras = None       # camera slots 1..N the user asked for; None until configuration arrives
        self._last_field_payload = None      # the last record we published to PG3 (loop guard)
        self._removed_camera_slots = set()
        self._names_lock = threading.Lock()
        self._published_camera_names = None  # {slot: name} last accepted by PG3 for the FR_CAMERA editor; None = not yet
        self._cfg_notice_keys = set()
        # Notices are stored by PG3 and survive restarts (an old Test Capture result, a re-enroll reminder...). A new
        # engine starts with a clean slate; anything still true is raised again by the configuration that follows.
        try:
            self.poly.Notices.clear()
        except Exception:
            LOGGER.debug("Could not clear stale notices", exc_info=True)
        # Early versions also stored a second copy of the settings under the key "customParams" (capital P). Nothing
        # reads it, but it kept an old settings snapshot around, so empty it.
        try:
            self.poly.send({"set": [{"key": "customParams", "value": {}}]}, "custom")
        except Exception:
            LOGGER.debug("Could not clear the legacy settings copy", exc_info=True)
        self.camera_configs = {}
        self.camera_nodes = {}
        self.person_states = {}
        self.person_nodes = {}
        self._removed_person_slots = set()
        # Recognition work queue contains camera indexes, not image payloads.
        # Each camera retains only its newest pending frame so a slow face
        # analysis can never build a stale-frame backlog.
        self.frame_queue = queue.Queue(maxsize=5)
        self.pending_frames = {}
        self.pending_cameras = set()
        self.stop_event = threading.Event()
        self.lock = threading.RLock()
        self.camera_threads = {}
        self.camera_processes = {}
        self.camera_latest = {}
        self.camera_latest_condition = threading.Condition(self.lock)
        # Per-camera transport mode. Wyze RTSPS is attempted persistently first;
        # cameras that immediately terminate the stream automatically fall back
        # to bounded one-shot captures instead of becoming unusable.
        self.camera_transport_mode = {}
        self.camera_health = {}
        self.camera_error_state = {}
        self.worker_thread = None
        self.housekeeping_thread = None
        self.go2rtc_process = None
        self.prev_gray = {}
        self.camera_active_until = {}
        self.last_recognition_by_camera = {}
        # Latest motion centroid is used to aim the targeted face scan at the
        # part of the picture where a person actually moved.
        self.motion_focus = {}
        # Motion diagnostics and robust changed-pixel trigger.  The legacy detector
        # used only whole-frame mean difference, which can miss a walking person
        # in a wide 1080p scene because the person occupies a small fraction of
        # the 64x36 motion-analysis image.
        self.motion_diag_last_log = {}
        self.motion_last_state = {}
        # Count enrollment attempts so the log clearly shows progress/failure.
        self.enrollment_attempts = {}
        self.yunet_detector = None
        self.yunet_input_size = None
        self.yunet_failed = False
        self.sface = None
        self._reported_failures = set()
        self.yunet_ort = None
        self.last_unknown_event = {}
        self.test_capture_requests = set()
        self.enroll_requests = queue.Queue()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        UNKNOWN_DIR.mkdir(parents=True, exist_ok=True)

    # ---- delegates to the generated controller node
    @property
    def address(self):
        return self.ctl.address

    def setDriver(self, driver, value, *args, **kwargs):
        return self.ctl.setDriver(driver, value, *args, **kwargs)

    def reportDrivers(self):
        return self.ctl.reportDrivers()

    def _apply_config_notices(self, notices):
        for key in list(self._cfg_notice_keys - set(notices)):
            try:
                self.poly.Notices.delete(key)
            except Exception:
                pass
        for key, text in notices.items():
            self.poly.Notices[key] = text
        self._cfg_notice_keys = set(notices)

    def on_params(self, params):
        """Apply the saved configuration page.

        The page is count-driven (config_adapter): turn the saved fields into the settings the engine reads, report
        any problems as notices, and keep the page itself tidy (add the fields the counts call for, drop the rest).
        """
        incoming = dict(params or {})
        effective, notices, cam_slots = config_adapter.effective_params(incoming)
        self.params = effective
        self.configured_cameras = cam_slots
        LOGGER.info("Configuration updated (%d parameters)", len(incoming))
        self._apply_config_notices(notices)
        self._sync_config_fields(incoming)

        # PG3x can deliver saved custom parameters after the START event, so reconcile the live runtime every time
        # configuration arrives: configured nodes exist immediately and their workers are available for commands.
        if self.started:
            try:
                self._reconcile()
                LOGGER.info(
                    "Runtime reconciled from configuration: %d camera(s) on, %d person(s); "
                    "face_match_threshold=%.3f presence_timeout=%ss",
                    len([c for c in self.camera_configs.values() if c.enabled]),
                    len(self.person_states),
                    self._match_threshold(),
                    _float(self.params.get("presence_timeout_sec"), 180),
                )
            except Exception:
                LOGGER.exception("Unable to reconcile runtime after configuration update")

    def _sync_config_fields(self, incoming):
        """Publish the record the page should hold (new fields for new counts, removed fields for lower counts)."""
        try:
            record = config_adapter.field_record(incoming)
            if record is None:
                self._last_field_payload = None
                return
            payload = json.dumps(record, sort_keys=True)
            if payload == self._last_field_payload:
                return                                   # already sent; waiting for PG3 to echo it back
            self._last_field_payload = payload
            LOGGER.info("Updating the configuration page: %d fields", len(record))
            self.poly.send({"set": [{"key": "customparams", "value": json.dumps(record)}]}, "custom")
        except Exception:
            LOGGER.exception("Could not update the configuration page fields")

    def _reconcile(self):
        """Make the live runtime match the saved configuration (idempotent, serialized)."""
        with self._reconcile_lock:
            self._load_configuration()
            self._load_faces()
            self._create_nodes()
            self._maybe_start_go2rtc()
            self._start_workers()
            self.query()

    def on_start(self):
        LOGGER.info("Starting Face Recognition %s", VERSION)
        self.started = True
        # Forget what IoX remembered from the previous run: nothing has been seen yet in THIS run.
        for driver in CONTROLLER_RESET_DRIVERS:
            try:
                self.setDriver(driver, 0, force=True)
            except Exception:
                LOGGER.exception("Could not reset controller status %s at start", driver)
        self._reconcile()

    def stop(self):
        LOGGER.info("Stopping Face Recognition")
        self.stop_event.set()
        self._stop_all_camera_processes()
        if self.yunet_ort is not None:
            try:
                self.yunet_ort.close()
            except Exception:
                pass
            self.yunet_ort = None
        if self.sface is not None:
            try:
                self.sface.close()
            except Exception:
                pass
            self.sface = None
        if self.go2rtc_process and self.go2rtc_process.poll() is None:
            try:
                self.go2rtc_process.terminate()
            except Exception:
                pass
        self.poly.stop()

    def discover(self, *args, **kwargs):
        LOGGER.info("Discover/reload requested")
        self._load_configuration()
        self._load_faces()
        self._create_nodes()
        self._start_workers()
        return True

    def on_long_poll(self):
        self._publish_camera_names()          # retries a publish that failed earlier; no-op when nothing changed
        self._cleanup_unknown_snapshots()
        self.query()

    def query(self, command=None):
        self.setDriver("CAM_COUNT", len([c for c in self.camera_configs.values() if c.enabled]))
        self.setDriver("PEOPLE_COUNT", len(self.person_states))
        self.setDriver("QUEUE_DEPTH", self.frame_queue.qsize())
        self.reportDrivers()
        return True

    def clear_events(self, command=None):
        self.setDriver("UNKNOWN_EVT", 0)
        for node in self.camera_nodes.values():
            node.setDriver("UNKNOWN_EVT", 0)
            node.setDriver("MOTION_NOFACE", 0)
        for node in self.person_nodes.values():
            node.setDriver("DETECT_EVT", 0)
            node.setDriver("ARRIVAL_EVT", 0)
        return True

    def _load_configuration(self):
        previous = dict(self.camera_configs)
        cams = {}
        for idx in range(1, 6):
            p = f"camera_{idx}_"
            cams[idx] = CameraConfig(
                index=idx,
                enabled=_bool(self.params.get(p + "enabled"), False),
                name=self.params.get(p + "name", f"Camera {idx}") or f"Camera {idx}",
                source_type=(self.params.get(p + "type", "rtsp") or "rtsp").strip().lower(),
                host=(self.params.get(p + "host", "") or "").strip(),
                port=_int(self.params.get(p + "port"), 554),
                user=self.params.get(p + "user", "") or "",
                password=self.params.get(p + "password", "") or "",
                stream=(self.params.get(p + "stream", "stream2") or "stream2").strip("/"),
                go2rtc_stream=(self.params.get(p + "go2rtc_stream", "") or "").strip(),
            )
        self.camera_configs = cams
        for idx, cfg in cams.items():
            old_cfg = previous.get(idx)
            if old_cfg is not None and self._camera_signature(old_cfg) != self._camera_signature(cfg):
                self._stop_camera_process(idx, reason="configuration changed")

        old_states = self.person_states
        states = {}
        for slot in range(1, 11):
            name = (self.params.get(f"person_{slot}_name", "") or "").strip()
            if name:
                prev = old_states.get(slot)
                states[slot] = prev if prev and prev.name == name else PersonState(slot=slot, name=name)
        self.person_states = states

    def _publish_camera_names(self):
        """Send the camera names to IoX (editor FR_CAMERA) when they differ from what PG3 last accepted.

        Called BEFORE person nodes are added: IoX formats a node's stored value with the names it holds at that moment
        and does not re-format an unchanged value later. If a camera is renamed while running, the people whose Last
        Camera is that camera are nudged afterwards so eisy-ui shows the new name too. Never raises.
        """
        try:
            names = camera_names(self.camera_configs, getattr(self.poly, "getValidName", None))
            with self._names_lock:
                previous = self._published_camera_names
                if names == previous:
                    return False
                self.poly.updateJsonProfile({"editors": [camera_names_editor(names)]}, {"waitResponse": True})
                self._published_camera_names = names
            LOGGER.info("Camera names published for Last Camera: %s", ", ".join(f"{i}={n}" for i, n in names.items()))
            if previous is not None:
                self._refresh_last_camera_text({i for i, n in names.items() if n != previous.get(i)})
            return True
        except Exception as err:
            LOGGER.warning("Could not publish the camera names (Last Camera will show the old names): %s", err)
            return False

    def _refresh_last_camera_text(self, cameras):
        """Make eisy-ui re-read the name for people whose Last Camera is one of the renamed `cameras`.

        IoX only formats a value when it changes, so each such person's value is moved to 0 and put back (1.5 s apart,
        the way the Bluelink plugin does it). A real sighting that arrives in between wins and is left alone.
        """
        todo = []
        for node in list(self.person_nodes.values()):
            try:
                cur = int(float(node.getDriver("LAST_CAM_NAME")))
            except (TypeError, ValueError):
                continue
            if cur in cameras:
                todo.append((node, cur))
        if not todo:
            return

        def work():
            for node, cur in todo:
                try:
                    node.setDriver("LAST_CAM_NAME", 0)
                    self.stop_event.wait(CAMERA_TEXT_GAP_SECS)
                    if str(node.getDriver("LAST_CAM_NAME")) in ("0", "0.0"):
                        node.setDriver("LAST_CAM_NAME", cur)
                    self.stop_event.wait(CAMERA_TEXT_GAP_SECS)
                except Exception:
                    LOGGER.exception("Could not refresh Last Camera for %s", getattr(node, "address", "?"))

        threading.Thread(target=work, name="fr-camera-text", daemon=True).start()

    @staticmethod
    def _zero_drivers(node, names, report):
        """Set the live-status drivers of a freshly created node to 0. report=False only changes the node object (so the
        addnode message itself carries zeros); report=True also sends each one to IoX, forced, because IoX may already
        hold a stale value that the node object does not know about."""
        for driver in names:
            try:
                node.setDriver(driver, 0, report=report, force=report)
            except Exception:
                LOGGER.exception("Could not reset %s on %s at start", driver, getattr(node, "address", "?"))

    def _create_nodes(self):
        self._publish_camera_names()
        for idx, cfg in self.camera_configs.items():
            if not cfg.enabled:
                continue
            addr = f"cam{idx}"
            node = self.camera_nodes.get(idx)
            if node is None:
                node = CameraNode(self.poly, self.address, addr, cfg.name, self, idx)
                self._zero_drivers(node, CAMERA_RESET_DRIVERS, report=False)
                self.poly.addNode(node, rename=True)
                self._zero_drivers(node, CAMERA_RESET_DRIVERS, report=True)
                self.camera_nodes[idx] = node
                LOGGER.info("Camera node active: %s(%s)", cfg.name, addr)
            elif node.name != cfg.name:
                self._rename_node(node, cfg.name)

        for slot, state in self.person_states.items():
            addr = f"person{slot}"
            self._removed_person_slots.discard(slot)
            node = self.person_nodes.get(slot)
            if node is None:
                node = PersonNode(self.poly, self.address, addr, state.name, self, slot)
                self._zero_drivers(node, PERSON_RESET_DRIVERS, report=False)
                self.poly.addNode(node, rename=True)
                self._zero_drivers(node, PERSON_RESET_DRIVERS, report=True)
                self.person_nodes[slot] = node
                LOGGER.info("Person node active: %s(%s)", state.name, addr)
            elif node.name != state.name:
                self._rename_node(node, state.name)
            node.setDriver("ENROLL_COUNT", len(state.encodings))

        self._remove_unconfigured_people()
        self._remove_unconfigured_cameras()

    def _rename_node(self, node, new_name):
        try:
            LOGGER.info("Renaming node %s: %s -> %s", node.address, node.name, new_name)
            node.rename(new_name)
        except Exception:
            LOGGER.exception("Could not rename node %s", node.address)

    def _remove_unconfigured_cameras(self):
        """Form mode only: delete camera nodes whose entry was removed from the Cameras list.

        A camera that is merely switched off (enabled = false) stays in the list and keeps its node.
        """
        if self.configured_cameras is None:
            return
        stale = {slot for slot in self.camera_nodes if slot not in self.configured_cameras}
        try:
            for row in (self.poly.getNodesFromDb() or []):
                match = re.fullmatch(r"cam(\d+)", str((row or {}).get("address", "")))
                if match and int(match.group(1)) not in self.configured_cameras:
                    stale.add(int(match.group(1)))
        except Exception:
            LOGGER.debug("Could not list nodes from the database", exc_info=True)
        for slot in self.configured_cameras:
            self._removed_camera_slots.discard(slot)
        for slot in sorted(stale):
            if slot in self._removed_camera_slots:
                continue
            self._removed_camera_slots.add(slot)
            self.camera_nodes.pop(slot, None)
            try:
                LOGGER.info("Removing node cam%s: it is no longer in the Cameras list", slot)
                self.poly.delNode(f"cam{slot}")
            except Exception:
                LOGGER.exception("Could not remove node cam%s", slot)

    def _remove_unconfigured_people(self):
        """Delete person nodes whose name was removed from the configuration.

        Covers both nodes created in this run and nodes left in IoX by an earlier run (the engine starts with an
        empty person_nodes, so those are found through the node database). Camera nodes are deliberately kept when a
        camera is only disabled, so programs that reference them survive a temporary disable.
        """
        stale = {slot for slot in self.person_nodes if slot not in self.person_states}
        try:
            for row in (self.poly.getNodesFromDb() or []):
                match = re.fullmatch(r"person(\d+)", str((row or {}).get("address", "")))
                if match and int(match.group(1)) not in self.person_states:
                    stale.add(int(match.group(1)))
        except Exception:
            LOGGER.debug("Could not list nodes from the database", exc_info=True)
        for slot in sorted(stale):
            if slot in self._removed_person_slots:
                continue
            self._removed_person_slots.add(slot)
            self.person_nodes.pop(slot, None)
            try:
                LOGGER.info("Removing node person%s: its name is no longer configured", slot)
                self.poly.delNode(f"person{slot}")
            except Exception:
                LOGGER.exception("Could not remove node person%s", slot)

    def _start_workers(self):
        """Ensure shared workers and every enabled camera worker are running."""
        self.stop_event.clear()

        if not self.worker_thread or not self.worker_thread.is_alive():
            self.worker_thread = threading.Thread(
                target=self._recognition_worker,
                name="face-worker",
                daemon=True
            )
            self.worker_thread.start()
            LOGGER.info("Recognition worker started")

        if not self.housekeeping_thread or not self.housekeeping_thread.is_alive():
            self.housekeeping_thread = threading.Thread(
                target=self._housekeeping_worker,
                name="face-housekeeping",
                daemon=True
            )
            self.housekeeping_thread.start()
            LOGGER.info("Housekeeping worker started")

        for idx, cfg in self.camera_configs.items():
            if cfg.enabled:
                self._ensure_camera_worker(idx)

    def _ensure_camera_worker(self, idx):
        cfg = self.camera_configs.get(idx)
        if not cfg or not cfg.enabled:
            return False
        existing = self.camera_threads.get(idx)
        if existing and existing.is_alive():
            return True
        t = threading.Thread(
            target=self._camera_worker,
            args=(idx,),
            name=f"camera-{idx}",
            daemon=True
        )
        self.camera_threads[idx] = t
        t.start()
        LOGGER.info(
            "Camera %s worker started: name=%s type=%s host=%s port=%s stream=%s",
            idx, cfg.name, cfg.source_type, cfg.host, cfg.port, cfg.stream
        )
        return True

    @staticmethod
    def _camera_signature(cfg):
        if not cfg:
            return None
        return (
            bool(cfg.enabled), (cfg.source_type or "").strip().lower(), cfg.host,
            int(cfg.port or 0), cfg.user, cfg.password, cfg.stream, cfg.go2rtc_stream,
        )

    def _camera_health_state(self, idx):
        with self.lock:
            return self.camera_health.setdefault(idx, {
                "failures": 0,
                "last_success": 0.0,
                "last_error": "",
                "backoff": 0.0,
            })

    def _update_camera_health_drivers(self, idx):
        node = self.camera_nodes.get(idx)
        if not node:
            return
        health = self._camera_health_state(idx)
        last_success = health.get("last_success", 0.0)
        age = int(max(0, time.time() - last_success)) if last_success else 0
        node.setDriver("FAILURES", int(health.get("failures", 0)))
        node.setDriver("LAST_OK_AGE", age)
        node.setDriver("RECONNECT_S", int(round(health.get("backoff", 0.0))))

    def _camera_success(self, idx):
        health = self._camera_health_state(idx)
        failures = int(health.get("failures", 0))
        was_online = bool(health.get("online", False))
        recovered = failures > 0
        health["failures"] = 0
        health["last_success"] = time.time()
        health["last_error"] = ""
        health["backoff"] = 0.0
        health["online"] = True
        self.camera_error_state.pop(idx, None)
        node = self.camera_nodes.get(idx)
        # Avoid calling setDriver for unchanged health values on every JPEG.
        if node and (not was_online or recovered):
            node.setDriver("ST", 1)
            node.setDriver("FAILURES", 0)
            node.setDriver("LAST_OK_AGE", 0)
            node.setDriver("RECONNECT_S", 0)
        if recovered:
            LOGGER.info("Camera %s stream recovered", idx)

    def _camera_failure(self, idx, exc, backoff):
        text = self._sanitize_error(str(exc), self.camera_configs.get(idx))
        health = self._camera_health_state(idx)
        health["failures"] = int(health.get("failures", 0)) + 1
        health["last_error"] = text
        health["backoff"] = float(backoff)
        health["online"] = False
        failures = health["failures"]
        node = self.camera_nodes.get(idx)
        if node:
            node.setDriver("ST", 0)
        self._update_camera_health_drivers(idx)

        # Log the first failure, when the message changes, and periodic summaries.
        previous = self.camera_error_state.get(idx)
        should_log = failures == 1 or previous != text or failures in (5, 10) or failures % 25 == 0
        self.camera_error_state[idx] = text
        if should_log:
            # A single TCP/RTSP interruption that immediately recovers is routine
            # camera/network behavior, not a PG3 warning condition. Keep it visible
            # at INFO and escalate only repeated/offline failures to WARNING.
            if failures == 1:
                LOGGER.info("Camera %s stream interrupted: %s; reconnect in %.1fs", idx, text, backoff)
            elif failures >= 3 or previous != text:
                LOGGER.warning(
                    "Camera %s stream failure: %d consecutive failures; reconnect in %.1fs; last error: %s",
                    idx, failures, backoff, text
                )

    def _stop_camera_process(self, idx, reason=None):
        with self.lock:
            proc = self.camera_processes.pop(idx, None)
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1)
                    except Exception:
                        pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                err_file = getattr(proc, "_fr_stderr_file", None)
                if err_file is not None:
                    err_file.close()
            except Exception:
                pass
        if reason:
            LOGGER.debug("Camera %s persistent stream stopped: %s", idx, reason)

    def _stop_all_camera_processes(self):
        for idx in list(self.camera_processes):
            self._stop_camera_process(idx, reason="node server stopping")

    @staticmethod
    def _sanitize_error(text, cfg=None):
        text = str(text or "")
        if cfg and cfg.user:
            variants = {cfg.user, urllib.parse.quote(cfg.user, safe="")}
            if cfg.password:
                variants.update({cfg.password, urllib.parse.quote(cfg.password, safe="")})
            for value in sorted((v for v in variants if v), key=len, reverse=True):
                text = text.replace(value, "***")
        # Also redact credentials embedded in any RTSP URL.
        text = re.sub(r'(?i)(rtsps?://)([^/@\s:]+)(?::[^@/\s]*)?@', r'\1***:***@', text)
        return text

    def _build_rtsp_url(self, cfg, scheme=None, port=None, stream=None):
        source_type = (cfg.source_type or "rtsp").strip().lower()
        if source_type not in ("rtsp", "rtsps", "wyze"):
            raise RuntimeError(f"Unsupported persistent camera type: {source_type}")
        if not cfg.host:
            raise RuntimeError("Camera host/IP is blank")

        # Respect an explicitly configured port. Port 322 is Wyze RTSPS while
        # 554 is ordinary RTSP. Older builds silently changed a Wyze camera set
        # to 554 back to 322, which made troubleshooting unnecessarily confusing.
        if scheme is None:
            if source_type == "rtsps" or (source_type == "wyze" and cfg.port != 554):
                scheme = "rtsps"
            elif cfg.port == 322:
                scheme = "rtsps"
            else:
                scheme = "rtsp"
        if port is None:
            if cfg.port:
                port = cfg.port
            else:
                port = 322 if scheme == "rtsps" else 554
        if stream is None:
            if source_type == "wyze":
                stream = "stream0" if (not cfg.stream or cfg.stream == "stream2") else cfg.stream
            else:
                stream = cfg.stream or ("stream0" if scheme == "rtsps" else "stream2")

        auth = ""
        if cfg.user:
            auth = urllib.parse.quote(cfg.user, safe="")
            if cfg.password:
                auth += ":" + urllib.parse.quote(cfg.password, safe="")
            auth += "@"
        return f"{scheme}://{auth}{cfg.host}:{port}/{str(stream).strip('/')}"

    def _rtsp_candidates(self, cfg):
        """Return the configured endpoint first, plus a safe Wyze alternate."""
        configured = self._build_rtsp_url(cfg)
        candidates = [(configured, (cfg.source_type or "rtsp").lower(), cfg.port)]
        source_type = (cfg.source_type or "rtsp").strip().lower()
        if source_type == "wyze":
            # Current Wyze firmware has appeared in both RTSPS/322 and RTSP/554
            # configurations. Try the alternate only after the configured endpoint
            # fails, without requiring the user to repeatedly edit PG3 parameters.
            alt_scheme, alt_port = ("rtsp", 554) if cfg.port == 322 else ("rtsps", 322)
            alt = self._build_rtsp_url(cfg, scheme=alt_scheme, port=alt_port, stream="stream0")
            if alt != configured:
                candidates.append((alt, alt_scheme, alt_port))
        return candidates

    def _start_persistent_ffmpeg(self, cfg, url=None, endpoint_label=None):
        url = url or self._build_rtsp_url(cfg)
        # Keep exactly one FFmpeg/RTSP(S) session open per enabled camera. FFmpeg
        # continuously decodes the live camera stream and emits only two JPEGs/sec
        # into the plugin. Recognition still runs at the configured idle/active
        # cadence; the socket itself is no longer repeatedly opened and closed.
        cmd = [
            _find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin",
            "-rtsp_transport", "tcp", "-i", url,
            "-an", "-vf", "fps=2",
            "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"
        ]
        LOGGER.info(
            "Camera %s opening persistent stream: type=%s host=%s port=%s stream=%s%s",
            cfg.index, cfg.source_type, cfg.host, cfg.port, cfg.stream,
            f" endpoint={endpoint_label}" if endpoint_label else ""
        )

        # A long-lived FFmpeg process must not use an unread stderr PIPE: even a
        # relatively small amount of diagnostics can eventually fill the pipe and
        # stall FFmpeg. A temporary file preserves the final error for diagnostics
        # without creating that back-pressure.
        err_file = tempfile.TemporaryFile(mode="w+b")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=err_file,
            bufsize=0, close_fds=True
        )
        proc._fr_stderr_file = err_file
        with self.lock:
            self.camera_processes[cfg.index] = proc
        return proc

    @staticmethod
    def _read_mjpeg_frame(stream, stop_event, max_bytes=8 * 1024 * 1024, idle_timeout=10.0):
        """Read one JPEG without allowing a dead live socket to block forever."""
        buffer = bytearray()
        last_data = time.monotonic()
        fd = stream.fileno()
        while not stop_event.is_set():
            # FreeBSD pipes are selectable. A healthy fps=2 stream should provide
            # data several times per second; ten seconds with no bytes is a real
            # transport stall and should force a clean reconnect.
            wait_for = max(0.1, min(1.0, idle_timeout - (time.monotonic() - last_data)))
            readable, _, _ = select.select([fd], [], [], wait_for)
            if not readable:
                if time.monotonic() - last_data >= idle_timeout:
                    raise TimeoutError(f"persistent stream produced no data for {idle_timeout:.0f}s")
                continue
            chunk = stream.read(4096)
            if not chunk:
                raise EOFError("FFmpeg stream ended")
            last_data = time.monotonic()
            buffer.extend(chunk)
            soi = buffer.find(b"\xff\xd8")
            if soi > 0:
                del buffer[:soi]
            elif soi < 0 and len(buffer) > 65536:
                del buffer[:-2]
            eoi = buffer.find(b"\xff\xd9", 2)
            if eoi >= 0:
                return bytes(buffer[:eoi + 2])
            if len(buffer) > max_bytes:
                raise RuntimeError("MJPEG frame exceeded safety limit")
        raise EOFError("Node server stopping")

    def _persistent_error_detail(self, proc, cfg, original_exc):
        """Capture useful FFmpeg stderr when a persistent process exits.

        stdout can reach EOF a fraction of a second before poll() reflects the
        process exit, so give FFmpeg a brief chance to finish and then collect
        the diagnostic. Credentials are sanitized before anything is logged.
        """
        detail = str(original_exc)
        if proc is None:
            return self._sanitize_error(detail, cfg)
        try:
            if proc.poll() is None:
                proc.wait(timeout=0.35)
        except Exception:
            pass
        err_file = getattr(proc, "_fr_stderr_file", None)
        if proc.poll() is not None and err_file is not None:
            try:
                err_file.flush()
                err_file.seek(0, 2)
                size = err_file.tell()
                err_file.seek(max(0, size - 4096))
                stderr_text = err_file.read().decode("utf-8", "ignore")[-1200:].strip()
                if stderr_text:
                    detail = stderr_text
            except Exception:
                pass
        return self._sanitize_error(detail, cfg)

    def _publish_camera_jpeg(self, idx, jpeg, capture_ms, last_sample):
        """Publish a captured JPEG to Test Capture and recognition consumers."""
        self._camera_success(idx)
        with self.camera_latest_condition:
            self.camera_latest[idx] = (time.time(), jpeg, capture_ms)
            self.camera_latest_condition.notify_all()

        active = time.time() < self.camera_active_until.get(idx, 0) or self._has_enrollment_for_camera(idx)
        interval = _float(self.params.get("active_sample_sec"), 0.75) if active else _float(self.params.get("idle_sample_sec"), 2.0)
        now = time.time()
        if now - last_sample >= max(0.2, interval):
            self._handle_camera_jpeg(idx, jpeg, capture_ms, last_sample)
            return now
        return last_sample

    def _camera_worker(self, idx):
        backoff_steps = (2.0, 5.0, 10.0, 20.0, 30.0)
        backoff_pos = 0
        last_sample = 0.0
        stream_signature = None
        persistent_fail_streak = 0
        fallback_until = 0.0
        endpoint_choice = 0

        while not self.stop_event.is_set():
            cfg = self.camera_configs.get(idx)
            if not cfg or not cfg.enabled:
                self._stop_camera_process(idx, reason="camera disabled")
                self.stop_event.wait(2)
                continue

            source_type = (cfg.source_type or "rtsp").strip().lower()
            now = time.time()

            # go2rtc is intentionally snapshot based because it is local HTTP.
            if source_type == "go2rtc":
                try:
                    started = time.perf_counter()
                    jpeg = self._capture_go2rtc_frame(cfg)
                    capture_ms = int((time.perf_counter() - started) * 1000)
                    backoff_pos = 0
                    last_sample = self._publish_camera_jpeg(idx, jpeg, capture_ms, last_sample)
                except Exception as exc:
                    delay = backoff_steps[min(backoff_pos, len(backoff_steps) - 1)]
                    self._camera_failure(idx, exc, delay)
                    backoff_pos = min(backoff_pos + 1, len(backoff_steps) - 1)
                    self.stop_event.wait(delay)
                    continue
                self.stop_event.wait(max(0.2, _float(self.params.get("idle_sample_sec"), 2.0)))
                continue

            # Adaptive snapshot fallback. A direct one-frame FFmpeg capture has
            # proven substantially more tolerant of cameras that reject or stall a
            # long-lived RTSP session. After repeated persistent failures, use the
            # bounded snapshot path for a while instead of reconnecting forever.
            snapshot_fallback = now < fallback_until
            if snapshot_fallback:
                self.camera_transport_mode[idx] = "snapshot-fallback"
                try:
                    started = time.perf_counter()
                    jpeg = self._capture_frame(cfg)
                    capture_ms = int((time.perf_counter() - started) * 1000)
                    if len(jpeg) < 1000:
                        raise RuntimeError("FFmpeg returned an invalid/empty JPEG")
                    backoff_pos = 0
                    last_sample = self._publish_camera_jpeg(idx, jpeg, capture_ms, last_sample)
                    active = time.time() < self.camera_active_until.get(idx, 0) or self._has_enrollment_for_camera(idx)
                    # Do not recreate the old rapid-connect storm. Enrollment is
                    # faster, but still never opens more than one connection/1.5s.
                    delay = 1.5 if active else max(3.0, _float(self.params.get("idle_sample_sec"), 2.0))
                    self.stop_event.wait(delay)
                except Exception as exc:
                    delay = backoff_steps[min(backoff_pos, len(backoff_steps) - 1)]
                    self._camera_failure(idx, exc, delay)
                    backoff_pos = min(backoff_pos + 1, len(backoff_steps) - 1)
                    self.stop_event.wait(delay)
                continue

            try:
                self.camera_transport_mode[idx] = "persistent"
                signature = self._camera_signature(cfg)
                if signature != stream_signature:
                    self._stop_camera_process(idx, reason="stream configuration refresh")
                    stream_signature = signature
                    endpoint_choice = 0
                candidates = self._rtsp_candidates(cfg)
                endpoint_choice = min(endpoint_choice, len(candidates) - 1)
                endpoint_url, endpoint_scheme, endpoint_port = candidates[endpoint_choice]
                proc = self.camera_processes.get(idx)
                if proc is None or proc.poll() is not None:
                    proc = self._start_persistent_ffmpeg(
                        cfg, url=endpoint_url, endpoint_label=f"{endpoint_scheme}:{endpoint_port}"
                    )
                started = time.perf_counter()
                jpeg = self._read_mjpeg_frame(proc.stdout, self.stop_event)
                capture_ms = int((time.perf_counter() - started) * 1000)
                if len(jpeg) < 1000:
                    raise RuntimeError("FFmpeg returned an invalid/empty JPEG")
                persistent_fail_streak = 0
                backoff_pos = 0
                last_sample = self._publish_camera_jpeg(idx, jpeg, capture_ms, last_sample)
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                proc = self.camera_processes.get(idx)
                detail = self._persistent_error_detail(proc, cfg, exc)
                self._stop_camera_process(idx, reason="stream failure")
                persistent_fail_streak += 1

                # If this is Wyze and an alternate endpoint exists, try it once
                # before falling back to snapshots. This handles 322/RTSPS vs
                # 554/RTSP firmware/configuration differences automatically.
                candidates = self._rtsp_candidates(cfg)
                if source_type == "wyze" and endpoint_choice + 1 < len(candidates):
                    endpoint_choice += 1
                    persistent_fail_streak = 0
                    backoff_pos = 0
                    LOGGER.warning(
                        "Camera %s configured Wyze endpoint failed (%s). Trying alternate endpoint %s:%s.",
                        idx, detail, candidates[endpoint_choice][1], candidates[endpoint_choice][2]
                    )
                    self.stop_event.wait(1.0)
                    continue

                if persistent_fail_streak >= 2:
                    fallback_sec = max(60.0, _float(self.params.get("stream_snapshot_fallback_sec"), 600.0))
                    fallback_until = time.time() + fallback_sec
                    persistent_fail_streak = 0
                    backoff_pos = 0
                    endpoint_choice = 0
                    self.camera_transport_mode[idx] = "snapshot-fallback"
                    LOGGER.warning(
                        "Camera %s persistent stream is not viable (%s). "
                        "Switching to controlled snapshot fallback for %.0f seconds.",
                        idx, detail, fallback_sec
                    )
                    self.stop_event.wait(2.0)
                    continue

                delay = backoff_steps[min(backoff_pos, len(backoff_steps) - 1)]
                self._camera_failure(idx, detail, delay)
                backoff_pos = min(backoff_pos + 1, len(backoff_steps) - 1)
                self.stop_event.wait(delay)

        self._stop_camera_process(idx, reason="camera worker exiting")

    def _has_enrollment_for_camera(self, camera_idx):
        # queue.Queue has no safe iterator API; its mutex-protected deque is used
        # only for a short read-only check here.
        try:
            with self.enroll_requests.mutex:
                return any(req[1] == camera_idx for req in self.enroll_requests.queue)
        except Exception:
            return False

    def _handle_camera_jpeg(self, idx, jpeg, capture_ms, last_sample=0.0):
        node = self.camera_nodes.get(idx)
        if node:
            node.setDriver("PROC_MS", capture_ms)
        motion = self._detect_motion(idx, jpeg)
        forced = idx in self.test_capture_requests
        if forced:
            self.test_capture_requests.discard(idx)
        periodic_due = (time.time() - self.last_recognition_by_camera.get(idx, 0)) >= _float(self.params.get("recognize_every_sec"), 30)
        enrollment = self._has_enrollment_for_camera(idx)
        if motion:
            self.camera_active_until[idx] = time.time() + _float(self.params.get("active_window_sec"), 8)
        if motion or periodic_due or forced or enrollment:
            item = {"camera": idx, "jpeg": jpeg, "motion": motion, "captured": time.time()}
            enqueue_camera = False
            with self.lock:
                # Always replace any older unprocessed frame from this camera.
                self.pending_frames[idx] = item
                if idx not in self.pending_cameras:
                    self.pending_cameras.add(idx)
                    enqueue_camera = True
            if enqueue_camera:
                try:
                    self.frame_queue.put_nowait(idx)
                except queue.Full:
                    with self.lock:
                        self.pending_cameras.discard(idx)
                        self.pending_frames.pop(idx, None)
                    LOGGER.warning("Recognition queue full; dropping frame from camera %s", idx)
        self.setDriver("QUEUE_DEPTH", self.frame_queue.qsize())

    def _capture_go2rtc_frame(self, cfg):
        stream = cfg.go2rtc_stream or f"camera{cfg.index}"
        api = (self.params.get("go2rtc_api", "http://127.0.0.1:1984") or "").rstrip("/")
        url = f"{api}/api/frame.jpeg?src={urllib.parse.quote(stream)}"
        with urllib.request.urlopen(url, timeout=8) as response:
            data = response.read()
        if len(data) < 1000:
            raise RuntimeError("go2rtc returned an invalid/empty JPEG")
        return data

    def _capture_frame(self, cfg):
        """Compatibility helper for non-worker callers.

        Persistent RTSP/RTSPS callers should normally consume camera_latest. This
        direct helper remains for go2rtc and as a bounded fallback.
        """
        source_type = (cfg.source_type or "rtsp").strip().lower()
        if source_type == "go2rtc":
            return self._capture_go2rtc_frame(cfg)
        last_error = None
        for url, endpoint_scheme, endpoint_port in self._rtsp_candidates(cfg):
            cmd = [
                _find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin",
                "-rtsp_transport", "tcp", "-i", url,
                "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"
            ]
            try:
                result = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, check=False
                )
            except subprocess.TimeoutExpired:
                last_error = f"ffmpeg snapshot timed out on {endpoint_scheme}:{endpoint_port}"
                continue
            if result.returncode == 0 and len(result.stdout) >= 1000:
                return result.stdout
            err = result.stderr.decode("utf-8", "ignore")[-500:]
            last_error = (
                f"ffmpeg capture failed ({result.returncode}) on {endpoint_scheme}:{endpoint_port}: "
                f"{self._sanitize_error(err, cfg)}"
            )
        raise RuntimeError(last_error or "ffmpeg snapshot capture failed")

    def _detect_motion(self, idx, jpeg):
        img = Image.open(io.BytesIO(jpeg)).convert("L").resize((64, 36))
        arr = np.asarray(img, dtype=np.int16)
        prev = self.prev_gray.get(idx)
        self.prev_gray[idx] = arr
        if prev is None:
            self.motion_last_state[idx] = False
            return False

        diff = np.abs(arr - prev)
        score = float(np.mean(diff))
        threshold = _float(self.params.get("motion_threshold"), 8.0)

        # v0.3.2: retain the original mean-difference trigger, but add a
        # changed-pixel trigger. A person walking through a wide-angle image can
        # alter only a few percent of the downsampled frame, leaving the global
        # mean below 8 even though the moving region itself is obvious.
        pixel_threshold = max(1.0, _float(self.params.get("motion_pixel_threshold"), 12.0))
        changed_mask = diff >= pixel_threshold
        changed_pixels = int(np.count_nonzero(changed_mask))
        changed_pct = (100.0 * changed_pixels / float(diff.size)) if diff.size else 0.0
        changed_pct_threshold = max(0.1, _float(
            self.params.get("motion_changed_pct_threshold"), 2.5
        ))
        mean_trigger = score >= threshold
        pixel_trigger = changed_pct >= changed_pct_threshold
        motion = mean_trigger or pixel_trigger

        # When motion exists, retain its centroid for a few seconds.  The face
        # detector can then magnify the relevant part of a wide-angle room
        # image instead of upsampling the entire 1080p frame.  Bias the point
        # upward because the face is usually above the body's motion centroid.
        if motion:
            ys, xs = np.nonzero(changed_mask)
            if len(xs) >= 3:
                x_norm = float(np.mean(xs)) / 63.0
                y_norm = float(np.mean(ys)) / 35.0
                y_norm = max(0.15, min(0.85, y_norm - 0.12))
                self.motion_focus[idx] = (time.time(), x_norm, y_norm)

        # Diagnostic logging is intentionally throttled. Log every state change
        # immediately, plus a periodic sample while stable, so a field log can
        # show whether motion was below threshold, accepted by mean score, or
        # accepted by changed-pixel percentage without flooding PG3.
        now = time.time()
        previous_state = self.motion_last_state.get(idx)
        log_sec = max(0.5, _float(self.params.get("motion_diag_log_sec"), 2.0))
        last_log = self.motion_diag_last_log.get(idx, 0.0)
        state_changed = previous_state is None or previous_state != motion
        if state_changed or (now - last_log) >= log_sec:
            LOGGER.info(
                "MOTION DIAG camera=%s motion=%s mean=%.2f/%.2f changed=%.2f%%/%0.2f%% pixels=%s/%s pixel_delta>=%.1f trigger=%s active_remaining=%.1fs",
                idx, int(motion), score, threshold, changed_pct, changed_pct_threshold,
                changed_pixels, diff.size, pixel_threshold,
                "mean" if mean_trigger else ("pixels" if pixel_trigger else "none"),
                max(0.0, self.camera_active_until.get(idx, 0.0) - now)
            )
            self.motion_diag_last_log[idx] = now
        self.motion_last_state[idx] = motion

        node = self.camera_nodes.get(idx)
        if node:
            node.setDriver("MOTION", 1 if motion else 0)
        return motion

    def _match_threshold(self):
        """Cosine-similarity threshold for 'same person' (OpenCV Zoo's SFace default is 0.363)."""
        return max(0.05, min(0.95, _float(self.params.get("face_match_threshold"), DEFAULT_THRESHOLD)))

    def _note_failure(self, key, label, exc):
        """Log a model/runtime failure once and surface it as a notice instead of spamming every frame."""
        if key in self._reported_failures:
            return
        self._reported_failures.add(key)
        LOGGER.error("%s failed: %s", label, exc)
        try:
            self.poly.Notices[key] = f"{label} failed: {exc}"
        except Exception:
            pass

    def _detect_faces(self, image, idx):
        """YuNet detection through the native ONNX Runtime bridge: ([{box, landmarks, score}], detail)."""
        if cv2 is None:
            raise RuntimeError("OpenCV cv2 module is unavailable")
        if not YUNET_MODEL.exists():
            raise RuntimeError(f"YuNet model missing: {YUNET_MODEL}")
        if not YUNET_ORT_BRIDGE.exists():
            raise RuntimeError(f"native YuNet bridge missing: {YUNET_ORT_BRIDGE}")

        score = max(0.30, min(0.99, _float(self.params.get("yunet_score_threshold"), 0.65)))
        nms = max(0.05, min(0.95, _float(self.params.get("yunet_nms_threshold"), 0.30)))
        top_k = max(1, min(10000, _int(self.params.get("yunet_top_k"), 5000)))

        if self.yunet_ort is None:
            try:
                self._ensure_sface()      # see _ensure_sface(): must precede the YuNet session (log level)
            except Exception as exc:
                self._note_failure("sface_runtime", "SFace face recognizer", exc)
            self.yunet_ort = NativeYuNet(YUNET_MODEL, YUNET_ORT_BRIDGE, threads=1)
            LOGGER.info(
                "YuNet ONNX Runtime detector loaded: model=%s runtime=%s bridge=%s score=%.2f",
                YUNET_MODEL.name, self.yunet_ort.runtime_version, YUNET_ORT_BRIDGE.name, score
            )
        return self.yunet_ort.detect_faces(image, score_threshold=score, nms_threshold=nms, top_k=top_k)

    def _ensure_sface(self):
        """Create the SFace session once. It is created BEFORE the YuNet session on purpose: ONNX Runtime keeps one
        process-wide logger whose level is set by the first session created, and the prebuilt YuNet bridge uses the
        noisy 'warning' level (hundreds of harmless graph-optimisation lines per model load)."""
        if self.sface is not None:
            return
        if not SFACE_MODEL.exists():
            raise RuntimeError(f"SFace model missing: {SFACE_MODEL}")
        if not SFACE_BRIDGE.exists():
            raise RuntimeError(f"native SFace bridge missing: {SFACE_BRIDGE}")
        self.sface = NativeSFace(SFACE_MODEL, SFACE_BRIDGE, threads=1)
        LOGGER.info(
            "SFace ONNX Runtime recognizer loaded: model=%s runtime=%s bridge=%s match threshold=%.3f",
            SFACE_MODEL.name, self.sface.runtime_version, SFACE_BRIDGE.name, self._match_threshold()
        )

    def _embed_faces(self, image, faces):
        """SFace embedding (128-d, L2-normalised) for every detected face; faces whose landmarks are unusable are skipped."""
        self._ensure_sface()
        embeddings = []
        for face in faces:
            try:
                embeddings.append(self.sface.embed(image, face["landmarks"]))
            except ValueError as exc:       # degenerate landmarks for this one face; the rest are still usable
                LOGGER.debug("Skipping face with unusable landmarks: %s", exc)
        return embeddings

    def _recognition_worker(self):
        while not self.stop_event.is_set():
            try:
                idx = self.frame_queue.get(timeout=1)
            except queue.Empty:
                continue
            item = None
            try:
                with self.lock:
                    item = self.pending_frames.pop(idx, None)
                    self.pending_cameras.discard(idx)
                if item is not None:
                    self._process_frame(item)
            except Exception:
                LOGGER.exception("Face processing failure")
            finally:
                self.frame_queue.task_done()
                self.setDriver("QUEUE_DEPTH", self.frame_queue.qsize())

    def _process_frame(self, item):
        idx = item["camera"]
        started = time.perf_counter()
        jpeg = item["jpeg"]
        image = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))

        enrollment = self._has_enrollment_for_camera(idx)
        faces = []
        scan_detail = "yunet"
        try:
            faces, scan_detail = self._detect_faces(image, idx)
            if faces:
                LOGGER.info("Camera %s YuNet found %s face(s) (%s)", idx, len(faces), scan_detail)
        except Exception as exc:
            self._note_failure("yunet_runtime", "YuNet face detector", exc)
            # Say so on the per-frame line too: "faces=0 ... detector[yunet]" read as a healthy empty scene for days
            # when the native bridge could not load, and the one-off error above is easy to miss in a long log.
            scan_detail = "yunet FAILED, no detection (see the notice on the plugin page)"

        encodings = []
        if faces:
            try:
                encodings = self._embed_faces(image, faces)
            except Exception as exc:
                self._note_failure("sface_runtime", "SFace face recognizer", exc)
        self.last_recognition_by_camera[idx] = time.time()

        node = self.camera_nodes.get(idx)
        if node:
            node.setDriver("FACE_SEEN", 1 if faces else 0)
            node.setDriver("FACE_COUNT", len(faces))
            node.setDriver("MOTION_NOFACE", 1 if item.get("motion") and not faces else 0)

        self._handle_enrollment_if_requested(idx, encodings, scan_detail=scan_detail)

        known_count = 0
        unknown_count = 0
        last_slot = 0
        last_strength = 0
        unknown_present = False

        threshold = self._match_threshold()
        for encoding in encodings:
            match, nearest = self._best_match(encoding, threshold)
            if match:
                slot, similarity = match
                strength = self._match_strength(similarity)
                known_count += 1
                last_slot = slot
                last_strength = strength
                self._record_known(slot, idx, similarity, strength)
            else:
                unknown_count += 1
                unknown_present = True
                if nearest:
                    near_slot, near_similarity = nearest
                    near_name = self.person_states.get(near_slot).name if self.person_states.get(near_slot) else str(near_slot)
                    LOGGER.info(
                        "Camera %s unmatched face: nearest=%s(slot %s) similarity=%.3f threshold=%.3f",
                        idx, near_name, near_slot, near_similarity, threshold
                    )

        if unknown_present:
            self._record_unknown(idx, jpeg)

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        self.setDriver("LAST_PROC_MS", elapsed_ms)
        self.setDriver("LAST_CAMERA", idx)
        if last_slot:
            self.setDriver("LAST_SLOT", last_slot)
        if node:
            node.setDriver("KNOWN_FACES", known_count)
            node.setDriver("UNKNOWN_FACES", unknown_count)
            node.setDriver("LAST_SLOT", last_slot)
            node.setDriver("MATCH_PCT", last_strength)
            node.setDriver("PROC_MS", elapsed_ms)

        suffix = f" detector[{scan_detail}]"
        LOGGER.info(
            "Camera %s: faces=%s known=%s unknown=%s processing=%sms%s",
            idx, len(faces), known_count, unknown_count, elapsed_ms, suffix
        )


    def _best_match(self, encoding, threshold):
        """Best cosine similarity across every enrolled sample of every person."""
        best_slot = None
        best_similarity_value = -1.0
        for slot, state in self.person_states.items():
            if not state.encodings:
                continue
            similarity = best_similarity(encoding, state.encodings)
            if similarity > best_similarity_value:
                best_similarity_value = similarity
                best_slot = slot
        nearest = (best_slot, best_similarity_value) if best_slot is not None else None
        if best_slot is not None and best_similarity_value >= threshold:
            return (best_slot, best_similarity_value), nearest
        return None, nearest

    def _match_strength(self, similarity):
        # User-facing indicator, NOT a calibrated probability: 50 sits at the match threshold, 100 is identical.
        return match_strength(similarity, self._match_threshold())

    def _record_known(self, slot, camera_idx, similarity, strength):
        now = time.time()
        state = self.person_states.get(slot)
        node = self.person_nodes.get(slot)
        if not state or not node:
            return
        absence_before = now - state.last_seen if state.last_seen else 999999
        # Treat a person as arriving when they have never been seen, when their
        # Present state has already timed out, or when the configured longer
        # absence threshold has elapsed.
        arrival = (
            state.last_seen == 0
            or state.present_since == 0
            or absence_before >= _float(self.params.get("arrival_absence_sec"), 900)
        )
        event_allowed = (now - state.last_event) >= _float(self.params.get("known_event_cooldown_sec"), 10)

        state.last_seen = now
        state.last_camera = camera_idx
        if state.present_since == 0 or arrival:
            state.present_since = now
        if event_allowed:
            state.last_event = now
            node.setDriver("DETECT_EVT", 1)
        if arrival:
            state.last_arrival_event = now
            node.setDriver("ARRIVAL_EVT", 1)
        node.setDriver("ST", 1)
        node.setDriver("LAST_SEEN", int(now))            # Unix timestamp (UOM 151): refreshed on EVERY recognised sighting, no cooldown
        node.setDriver("MATCH_PCT", strength)
        node.setDriver("LAST_CAM_NAME", camera_idx)      # a named value: eisy-ui shows the camera's name
        # Do not write GV3=0 on every subsequent recognized frame. Housekeeping
        # holds the Arrival Event high for event_reset_sec and clears it there.
        node.setDriver("FACE_SIM", int(round(max(0.0, min(1.0, float(similarity))) * 1000)))

    def _record_unknown(self, camera_idx, jpeg):
        now = time.time()
        cooldown = _float(self.params.get("unknown_event_cooldown_sec"), 15)
        if now - self.last_unknown_event.get(camera_idx, 0) < cooldown:
            return
        self.last_unknown_event[camera_idx] = now
        self.setDriver("UNKNOWN_EVT", 1)
        node = self.camera_nodes.get(camera_idx)
        if node:
            node.setDriver("UNKNOWN_EVT", 1)
        if _bool(self.params.get("retain_unknown_snapshots"), False):
            filename = UNKNOWN_DIR / f"unknown_cam{camera_idx}_{int(now)}.jpg"
            filename.write_bytes(jpeg)

    def request_enrollment(self, person_slot):
        camera_idx = _int(self.params.get("enroll_camera"), 1)
        if camera_idx not in self.camera_configs or not self.camera_configs[camera_idx].enabled:
            enabled = sorted(
                idx for idx, cfg in self.camera_configs.items() if cfg and cfg.enabled
            )
            if len(enabled) == 1:
                configured = camera_idx
                camera_idx = enabled[0]
                LOGGER.warning(
                    "Configured enrollment camera %s is not enabled; using sole enabled Camera %s.",
                    configured, camera_idx
                )
                self.poly.Notices["enroll_camera"] = (
                    f"Enrollment camera {configured} is not enabled; automatically using Camera {camera_idx}."
                )
            elif not enabled:
                LOGGER.warning("Enrollment requested but no cameras are enabled")
                self.poly.Notices["enroll_camera"] = "Enrollment cannot start because no cameras are enabled."
                return
            else:
                LOGGER.warning(
                    "Enrollment camera %s is not enabled and %s cameras are enabled; select enroll_camera explicitly.",
                    camera_idx, len(enabled)
                )
                self.poly.Notices["enroll_camera"] = (
                    f"Enrollment camera {camera_idx} is not enabled. Set enroll_camera to one of: "
                    + ", ".join(str(i) for i in enabled)
                )
                return
        if not self._ensure_camera_worker(camera_idx):
            self.poly.Notices["enroll_camera"] = f"Unable to start enrollment camera {camera_idx}."
            return
        # Drop any stale pending analysis image before enrollment begins.
        # A frame already being analyzed may finish, but all newly queued work
        # for this camera will always point at its latest frame.
        with self.lock:
            self.pending_frames.pop(camera_idx, None)
        # Replace an older pending request for the same person/camera rather
        # than stacking multiple 30-second enrollment windows.
        kept = []
        try:
            while True:
                old_req = self.enroll_requests.get_nowait()
                if not (old_req[0] == person_slot and old_req[1] == camera_idx):
                    kept.append(old_req)
                else:
                    self.enrollment_attempts.pop(tuple(old_req), None)
        except queue.Empty:
            pass
        for old_req in kept:
            self.enroll_requests.put(old_req)
        requested_at = time.time()
        req = (person_slot, camera_idx, requested_at)
        self.enrollment_attempts[req] = 0
        self.enroll_requests.put(req)
        # Keep the enrollment camera at the active sample rate for the full
        # enrollment window; the persistent stream itself stays connected.
        self.camera_active_until[camera_idx] = time.time() + 30
        state = self.person_states.get(person_slot)
        name = state.name if state else f"slot {person_slot}"
        LOGGER.info(
            "Enrollment requested for %s using camera %s; waiting up to 30 seconds for exactly one visible face",
            name, camera_idx
        )
        self.poly.Notices["enroll_wait"] = (
            f"Enrollment for {name}: stand in front of Camera {camera_idx}. "
            "Waiting up to 30 seconds for exactly one visible face."
        )

    def _handle_enrollment_if_requested(self, camera_idx, encodings, scan_detail=""):
        pending = []
        handled = False
        while True:
            try:
                req = self.enroll_requests.get_nowait()
            except queue.Empty:
                break
            slot, req_camera, requested = req
            key = (slot, req_camera, requested)
            if req_camera != camera_idx or handled:
                pending.append(req)
                continue
            if time.time() - requested > 30:
                self.enrollment_attempts.pop(key, None)
                self.poly.Notices["enroll_timeout"] = f"Enrollment timed out for person slot {slot}."
                LOGGER.warning("Enrollment timed out for person slot %s on Camera %s", slot, camera_idx)
                continue

            attempt = self.enrollment_attempts.get(key, 0) + 1
            self.enrollment_attempts[key] = attempt
            state = self.person_states.get(slot)
            name = state.name if state else f"slot {slot}"

            if len(encodings) != 1:
                LOGGER.info(
                    "Enrollment attempt %s for %s on Camera %s: %s face(s) found (%s)",
                    attempt, name, camera_idx, len(encodings), scan_detail or "scan"
                )
                # Keep the request alive; the newest camera frame will be tried
                # again automatically until one usable face is found or 30 sec
                # expires. Avoid rewriting the PG3 notice on every frame.
                if attempt == 1 or attempt % 5 == 0:
                    self.poly.Notices["enroll_face"] = (
                        f"Enrollment attempt {attempt}: need exactly one visible face; still trying."
                    )
                pending.append(req)
                continue

            if not state:
                self.enrollment_attempts.pop(key, None)
                self.poly.Notices["enroll_person"] = f"Person slot {slot} is not configured."
                continue

            state.encodings.append(encodings[0].tolist())
            self._save_faces()
            node = self.person_nodes.get(slot)
            if node:
                node.setDriver("ENROLL_COUNT", len(state.encodings))
            self.enrollment_attempts.pop(key, None)
            try:
                self.poly.Notices.delete("enroll_face")
                self.poly.Notices.delete("enroll_timeout")
                self.poly.Notices.delete("enroll_wait")
            except Exception:
                pass
            LOGGER.info(
                "Enrollment sample %s saved for %s on attempt %s (%s)",
                len(state.encodings), state.name, attempt, scan_detail or "scan"
            )
            handled = True
        for req in pending:
            self.enroll_requests.put(req)

    def clear_enrollment(self, person_slot):
        state = self.person_states.get(person_slot)
        if not state:
            return
        state.encodings = []
        self._save_faces()
        node = self.person_nodes.get(person_slot)
        if node:
            node.setDriver("ENROLL_COUNT", 0)
        LOGGER.info("Enrollment cleared for %s", state.name)

    def request_test_capture(self, camera_idx):
        cfg = self.camera_configs.get(camera_idx)
        if not cfg or not cfg.enabled:
            self.poly.Notices["test_capture"] = f"Camera {camera_idx} is not enabled."
            LOGGER.warning("Test Capture rejected: camera %s is not enabled", camera_idx)
            return False

        LOGGER.info(
            "Test Capture requested for camera %s: name=%s type=%s host=%s port=%s stream=%s",
            camera_idx, cfg.name, cfg.source_type, cfg.host, cfg.port, cfg.stream
        )
        # Do not make the PG3 command thread wait on network/FFmpeg.
        threading.Thread(
            target=self._run_test_capture,
            args=(camera_idx,),
            name=f"test-capture-{camera_idx}",
            daemon=True
        ).start()
        return True

    def _run_test_capture(self, camera_idx):
        cfg = self.camera_configs.get(camera_idx)
        node = self.camera_nodes.get(camera_idx)
        if not cfg:
            return
        started = time.perf_counter()
        try:
            self._ensure_camera_worker(camera_idx)
            source_type = (cfg.source_type or "rtsp").strip().lower()
            if source_type == "go2rtc":
                jpeg = self._capture_go2rtc_frame(cfg)
                capture_ms = int((time.perf_counter() - started) * 1000)
            else:
                # Use the already-open persistent stream instead of creating a
                # second RTSPS connection. Wait for a fresh frame if necessary.
                deadline = time.time() + 15.0
                jpeg = None
                capture_ms = 0
                with self.camera_latest_condition:
                    while time.time() < deadline and not self.stop_event.is_set():
                        latest = self.camera_latest.get(camera_idx)
                        if latest and time.time() - latest[0] <= 3.0:
                            _, jpeg, capture_ms = latest
                            break
                        self.camera_latest_condition.wait(timeout=min(1.0, max(0.1, deadline - time.time())))
                if jpeg is None:
                    health = self._camera_health_state(camera_idx)
                    detail = health.get("last_error") or "no fresh frame received from persistent stream"
                    raise RuntimeError(detail)
            if node:
                node.setDriver("ST", 1)
                node.setDriver("PROC_MS", capture_ms)
            self.poly.Notices["test_capture"] = (
                f"Camera {camera_idx} Test Capture successful: "
                f"{len(jpeg)} bytes in {int((time.perf_counter() - started) * 1000)} ms."
            )
            LOGGER.info(
                "Camera %s Test Capture successful from camera worker: %d JPEG bytes; no image retained",
                camera_idx, len(jpeg)
            )
        except Exception as exc:
            if node:
                node.setDriver("ST", 0)
            text = self._sanitize_error(str(exc), cfg)
            self.poly.Notices["test_capture"] = f"Camera {camera_idx} Test Capture failed: {text}"
            LOGGER.warning("Camera %s Test Capture failed: %s", camera_idx, text)

    def _housekeeping_worker(self):
        last_health_report = 0.0
        while not self.stop_event.wait(1):
            now = time.time()
            reset = _float(self.params.get("event_reset_sec"), 5)
            presence_timeout = _float(self.params.get("presence_timeout_sec"), 180)
            for slot, state in list(self.person_states.items()):
                node = self.person_nodes.get(slot)
                if not node:
                    continue
                if state.last_event and now - state.last_event >= reset:
                    node.setDriver("DETECT_EVT", 0)
                if state.last_arrival_event and now - state.last_arrival_event >= reset:
                    node.setDriver("ARRIVAL_EVT", 0)
                    state.last_arrival_event = 0.0
                if state.last_seen and now - state.last_seen >= presence_timeout:
                    node.setDriver("ST", 0)
                    state.present_since = 0
            if now - last_health_report >= 10:
                stale_timeout = max(5.0, _float(self.params.get("stale_frame_timeout_sec"), 15))
                for cam in list(self.camera_nodes):
                    health = self._camera_health_state(cam)
                    last_success = float(health.get("last_success", 0.0) or 0.0)
                    age = (now - last_success) if last_success else 0.0
                    if last_success and age >= stale_timeout:
                        proc = self.camera_processes.get(cam)
                        if proc is not None and proc.poll() is None:
                            # A live FFmpeg process can stop delivering JPEGs while the
                            # RTSPS TCP session remains open. Treat freshness, not process
                            # existence, as camera health and force the blocked reader to EOF.
                            health["online"] = False
                            health["last_error"] = f"stale stream: no JPEG for {int(age)} seconds"
                            node = self.camera_nodes.get(cam)
                            if node:
                                node.setDriver("ST", 0)
                            LOGGER.warning(
                                "Camera %s stream stale: no JPEG received for %ds (limit %.0fs); recycling FFmpeg",
                                cam, int(age), stale_timeout
                            )
                            self._stop_camera_process(cam, reason="stale-frame watchdog")
                    self._update_camera_health_drivers(cam)
                last_health_report = now
            for cam, event_time in list(self.last_unknown_event.items()):
                if now - event_time >= reset:
                    node = self.camera_nodes.get(cam)
                    if node:
                        node.setDriver("UNKNOWN_EVT", 0)
                    if all(now - t >= reset for t in self.last_unknown_event.values()):
                        self.setDriver("UNKNOWN_EVT", 0)

    def _load_faces(self):
        total = 0
        if FACES_FILE.exists():
            try:
                FACES_FILE.chmod(0o600)
                raw = json.loads(FACES_FILE.read_text(encoding="utf-8"))
                if raw.get("model") != FACES_MODEL_TAG:
                    LOGGER.warning("Ignoring %s: it was written for model %r, not %r", FACES_FILE.name, raw.get("model"), FACES_MODEL_TAG)
                else:
                    for slot_s, item in raw.get("people", {}).items():
                        slot = int(slot_s)
                        state = self.person_states.get(slot)
                        if state and item.get("name") == state.name:
                            state.encodings = item.get("encodings", [])
                            total += len(state.encodings)
            except Exception:
                LOGGER.exception("Unable to load face enrollment database")
        self._legacy_faces_notice(total)

    def _legacy_faces_notice(self, current_samples):
        """The dlib-era data/faces.json cannot be reused (different model); tell the user once, never touch the file."""
        key = "legacy_faces"
        try:
            if current_samples > 0 or not LEGACY_FACES_FILE.exists():
                self.poly.Notices.delete(key)
                return
            old = json.loads(LEGACY_FACES_FILE.read_text(encoding="utf-8"))
            old_total = sum(len(p.get("encodings", [])) for p in old.get("people", {}).values())
            if old_total:
                self.poly.Notices[key] = (
                    "Face samples saved by the previous dlib-based version cannot be used with the new SFace recognizer. "
                    "Re-enroll each person with Capture Enrollment Sample. The old data/faces.json is left untouched."
                )
            else:
                self.poly.Notices.delete(key)
        except Exception:
            LOGGER.debug("Could not inspect legacy faces file", exc_info=True)

    def _save_faces(self):
        payload = {"version": 2, "model": FACES_MODEL_TAG, "people": {}}
        for slot, state in self.person_states.items():
            payload["people"][str(slot)] = {"name": state.name, "encodings": state.encodings}
        fd, name = tempfile.mkstemp(prefix=".faces_sface-", suffix=".tmp", dir=DATA_DIR)
        tmp = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(payload, out)
            tmp.replace(FACES_FILE)
        finally:
            tmp.unlink(missing_ok=True)
        self._legacy_faces_notice(sum(len(s.encodings) for s in self.person_states.values()))

    def _maybe_start_go2rtc(self):
        if not _bool(self.params.get("go2rtc_autostart"), False):
            return
        binary = Path(self.params.get("go2rtc_binary", "bin/go2rtc"))
        if not binary.is_absolute():
            binary = BASE_DIR / binary
        config = Path(self.params.get("go2rtc_config", "data/go2rtc.yaml"))
        if not config.is_absolute():
            config = BASE_DIR / config
        if not binary.exists():
            self.poly.Notices["go2rtc"] = f"go2rtc autostart requested but binary not found: {binary}"
            return
        try:
            self.go2rtc_process = subprocess.Popen([str(binary), "-config", str(config)], cwd=str(BASE_DIR))
            LOGGER.info("Started go2rtc pid=%s", self.go2rtc_process.pid)
        except Exception:
            LOGGER.exception("Unable to start go2rtc")

    def _cleanup_unknown_snapshots(self):
        if not UNKNOWN_DIR.exists():
            return
        days = max(0, _int(self.params.get("unknown_retention_days"), 3))
        cutoff = time.time() - days * 86400
        try:
            for path in UNKNOWN_DIR.glob("unknown_*.jpg"):
                if path.stat().st_mtime < cutoff:
                    path.unlink(missing_ok=True)
        except Exception:
            LOGGER.exception("Unable to clean unknown snapshots")

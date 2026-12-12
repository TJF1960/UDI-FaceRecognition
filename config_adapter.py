"""Count-driven configuration: the user says HOW MANY people and cameras, the plugin creates the fields for them.

Hand-maintained, pure functions (no udi_interface), unit-tested.

Fresh install: the configuration page has only `number_of_people`, `number_of_cameras` and three everyday settings.
Once the user saves, field_record() returns the full record -- one `person_N_name` per person, one block of
`camera_N_name/type/host/user/password` per camera -- and the plugin publishes it, so the page grows to match.
Lowering a number removes the extra fields (their nodes are removed too). effective_params() turns the saved record into
the flat settings FaceEngine reads (camera enabled/port/stream derived from the camera type).

Slots are plain positions: person_3 is always node `person3`, camera_2 always `cam2`. A blank person name means "no
person in that slot" (no node) so nobody else's address moves.
"""
import re

MAX_PEOPLE = 10
MAX_CAMERAS = 5
CAMERA_TYPES = ("rtsp", "rtsps", "wyze")

# everyday settings always shown (key -> default text)
EVERYDAY = (
    ("face_match_threshold", "0.363"),
    ("presence_timeout_sec", "180"),
    ("arrival_absence_sec", "900"),
)
# per-camera fields shown for every camera (suffix -> default text; name default is "Camera N")
CAMERA_FIELDS = ("name", "type", "host", "port", "stream", "user", "password")   # port/stream: blank until the user fills them

# Advanced settings are NOT shown. They keep working if a user adds them by hand; one left at its default is cleaned up.
HIDDEN_DEFAULTS = {
    "yunet_score_threshold": "0.65", "yunet_nms_threshold": "0.30", "yunet_top_k": "5000",
    "stream_snapshot_fallback_sec": "600", "idle_sample_sec": "2.0", "active_sample_sec": "0.75",
    "active_window_sec": "8", "known_event_cooldown_sec": "10", "unknown_event_cooldown_sec": "15",
    "event_reset_sec": "5", "motion_threshold": "8.0", "motion_pixel_threshold": "12.0",
    "motion_changed_pct_threshold": "2.5", "motion_diag_log_sec": "2.0", "recognize_every_sec": "30",
    "stale_frame_timeout_sec": "15", "retain_unknown_snapshots": "false", "unknown_retention_days": "3",
    "go2rtc_api": "http://127.0.0.1:1984", "go2rtc_binary": "bin/go2rtc", "go2rtc_config": "data/go2rtc.yaml",
    "go2rtc_autostart": "false",
}
# keys left in the record by whatever plugin used this slot before; never ours
FOREIGN_KEYS = ("IP_Address", "Port", "Username", "Password", "Json_Nodes_Names", "Custom_Name")

_CAM_KEY = re.compile(r"^camera_(\d+)_")
_PERSON_KEY = re.compile(r"^person_(\d+)_name$")


def _s(v):
    return "" if v is None else str(v).strip()


def _same_number(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return _s(a).lower() == _s(b).lower()


def _bool(v, default):
    if v is None or _s(v) == "":
        return default
    return _s(v).lower() in ("1", "true", "yes", "on")


def _parse_count(raw, limit):
    """(count or None, notice or None). None = absent / unreadable."""
    text = _s(raw)
    if not text:
        return None, None
    try:
        value = float(text)
    except ValueError:
        return None, f"'{text}' is not a number; enter a whole number from 0 to {limit}."
    if value != value:
        return None, f"Enter a whole number from 0 to {limit}."
    n = int(value)
    if n < 0:
        return 0, f"The number cannot be negative; using 0."
    if n > limit:
        return limit, f"The maximum is {limit}; using {limit}."
    return n, None


def _infer_people(params):
    top = 0
    for key, val in params.items():
        m = _PERSON_KEY.match(key)
        if m and _s(val) and 1 <= int(m.group(1)) <= MAX_PEOPLE:
            top = max(top, int(m.group(1)))
    return top


def _infer_cameras(params):
    top = 0
    for key, val in params.items():
        m = re.match(r"^camera_(\d+)_host$", key)
        if m and _s(val) and 1 <= int(m.group(1)) <= MAX_CAMERAS:
            top = max(top, int(m.group(1)))
    return top


def counts(params):
    """(people, cameras, notices). A missing count is worked out from the fields already filled in."""
    notices = {}
    people, note = _parse_count(params.get("number_of_people"), MAX_PEOPLE)
    if note:
        notices["cfg_people_count"] = "Number of people: " + note
    if people is None:
        people = _infer_people(params)
    cams, note = _parse_count(params.get("number_of_cameras"), MAX_CAMERAS)
    if note:
        notices["cfg_cameras_count"] = "Number of cameras: " + note
    if cams is None:
        cams = _infer_cameras(params)
    return people, cams, notices


def _transport(ctype):
    """(port text, stream) the camera type implies."""
    return ("554", "stream2") if ctype == "rtsp" else ("322", "stream0")


def effective_params(params):
    """(flat settings for FaceEngine, notices, configured camera slots).

    notices is the COMPLETE set of configuration problems right now (the caller clears any that are gone).
    """
    params = dict(params or {})
    people_n, cams_n, notices = counts(params)
    out = dict(params)

    # ---- people
    seen = set()
    for slot in range(1, MAX_PEOPLE + 1):
        name = _s(params.get(f"person_{slot}_name")) if slot <= people_n else ""
        if name and name.casefold() in seen:
            notices[f"cfg_person_dup_{slot}"] = f"Person {slot}: '{name}' is already used in another slot; it is ignored."
            name = ""
        if name:
            seen.add(name.casefold())
        out[f"person_{slot}_name"] = name

    # ---- cameras
    first_enabled = None
    for slot in range(1, MAX_CAMERAS + 1):
        p = f"camera_{slot}_"
        if slot > cams_n:
            out[p + "enabled"] = "false"
            continue
        ctype = _s(params.get(p + "type")).lower() or "rtsp"
        if ctype not in CAMERA_TYPES:
            notices[f"cfg_cam_type_{slot}"] = (
                f"Camera {slot}: type '{ctype}' is not supported (use rtsp, rtsps or wyze); using rtsp."
            )
            ctype = "rtsp"
        host = _s(params.get(p + "host"))
        enabled = bool(host) and _bool(params.get(p + "enabled"), True)
        if not host:
            notices[f"cfg_cam_host_{slot}"] = f"Camera {slot}: enter the camera's host / IP address to switch it on."
        port, stream = _transport(ctype)
        out[p + "name"] = _s(params.get(p + "name")) or f"Camera {slot}"
        out[p + "type"] = ctype
        out[p + "host"] = host
        out[p + "user"] = _s(params.get(p + "user"))
        out[p + "password"] = str(params.get(p + "password") or "")
        out[p + "enabled"] = "true" if enabled else "false"
        # Port and stream are the user's: blank means "use the default for this camera type", anything typed is used.
        raw_port = _s(params.get(p + "port"))
        if raw_port:
            try:
                number = int(float(raw_port))
                if not 1 <= number <= 65535:
                    raise ValueError
                port = str(number)
            except ValueError:
                notices[f"cfg_cam_port_{slot}"] = (
                    f"Camera {slot}: port '{raw_port}' is not a number from 1 to 65535; using {port}."
                )
        out[p + "port"] = port
        out[p + "stream"] = _s(params.get(p + "stream")).strip("/") or stream
        if enabled and first_enabled is None:
            first_enabled = slot

    # ---- enrolment camera (a camera NUMBER, like before; only asked for when there are 2+ cameras)
    wanted = _s(params.get("enroll_camera"))
    chosen = None
    if wanted:
        try:
            chosen = int(float(wanted))
        except ValueError:
            chosen = None
        if chosen is None or not 1 <= chosen <= max(cams_n, 1):
            notices["cfg_enroll_camera"] = (
                f"Enrollment camera '{wanted}' is not one of your cameras (1 to {max(cams_n, 1)}); "
                "using the first camera that is on."
            )
            chosen = None
    out["enroll_camera"] = str(chosen or first_enabled or 1)
    return out, notices, set(range(1, cams_n + 1))


def field_record(params):
    """The record the configuration page SHOULD hold, tidily ordered, or None when nothing needs changing.

    Adds the fields the counts call for (never overwriting what the user typed), removes fields beyond the counts and
    the clutter nobody asked for (hidden settings still at their default, another plugin's leftovers).
    """
    params = dict(params or {})
    people_n, cams_n, _notices = counts(params)
    want = {}

    want["number_of_people"] = str(people_n)
    for slot in range(1, people_n + 1):
        want[f"person_{slot}_name"] = _s(params.get(f"person_{slot}_name"))
    want["number_of_cameras"] = str(cams_n)
    for slot in range(1, cams_n + 1):
        for field in CAMERA_FIELDS:
            key = f"camera_{slot}_{field}"
            if key in params:
                want[key] = params[key] if field == "password" else _s(params[key])
            else:
                want[key] = {"name": f"Camera {slot}", "type": "rtsp"}.get(field, "")
    if cams_n >= 2:
        want["enroll_camera"] = _s(params.get("enroll_camera")) or "1"
    for key, default in EVERYDAY:
        want[key] = _s(params.get(key)) or default

    reserved = set(want)
    for key, val in params.items():
        if key in reserved or key in FOREIGN_KEYS:
            continue
        if key == "enroll_camera":
            continue                                         # only kept while there are 2+ cameras (handled above)
        m = _CAM_KEY.match(key)
        if m:
            slot = int(m.group(1))
            if slot > cams_n:
                continue                                     # a camera that no longer exists
            suffix = key[m.end():]
            if (suffix == "enabled" and _bool(val, True)) or (suffix == "go2rtc_stream" and not _s(val)):
                continue                                     # leftovers that say nothing
        m = _PERSON_KEY.match(key)
        if m and int(m.group(1)) > people_n:
            continue
        if key in HIDDEN_DEFAULTS and _same_number(val, HIDDEN_DEFAULTS[key]):
            continue                                         # nobody changed it: keep the page tidy
        want[key] = val

    current = {k: v for k, v in params.items()}
    return None if want == current else want

# FaceRecognition v0.9.2 for eISY and IoX

Local facial recognition for the eisy using RTSP/RTSPS cameras (Tapo, Wyze Cam v3 RTSPS and other standard RTSP cameras). Everything runs on the eisy -- no cloud service -- and only numeric face embeddings are stored, never photographs of enrolled people.

Faces are **found** by OpenCV Zoo's YuNet and **identified** by OpenCV Zoo's SFace. Both are small ONNX models run through the eisy's own ONNX Runtime by two tiny native bridges, so there is no dlib, no CPU-instruction (AVX) requirement, no compiler or source build during normal operation when the bundled bridges are compatible.

## What you get in IoX
* **Face Recognition Controller** -- cameras/people configured, recognition queue depth, last processing time, last camera / person slot (the controller shows the camera's number), and an **Unknown Event** flag. Commands: *Query*, *Reload Configuration*, *Clear Events*.
* **One camera node per camera you set up** -- Camera Online, Motion, Face Detected, Known / Unknown Faces, Faces, Match Strength, Process Time, Motion / No Face, Unknown Event, plus stream-health values. Command: *Test Capture*.
* **One person node per name you enter** -- Present / Away, **Last Seen** (the date and time of the person's most recent recognition), Detected Event, Arrival Event, Match Strength, **Last Camera** (shown by the name you gave the camera, e.g. *Kitchen* or *Front Yard*; *None* until the person has been seen), Enrollment Samples, Face Similarity x1000. Commands: *Capture Enrollment Sample*, *DELETE ALL FACE SAMPLES*.

Use the Present/Away, Detected, Arrival and Unknown flags in programs (for example "when Ann arrives, turn on the entry light"). In a program, Last Camera is a choice list named after your cameras; if you rename a camera the list follows the new name.

## Last Seen timestamp
Every person node has a **Last Seen** value: the date and time (a Unix timestamp, shown by IoX as a date/time) of the last moment that person's face was recognised. It is refreshed on **every** recognised sighting -- unlike the Detected Event flag it has no cooldown -- and it is kept when the plugin restarts. It is set only by a recognised person: an unknown face, or someone else being seen, does not change it. Until a person has been recognised for the first time it holds 0, which IoX may show as 1 January 1970 (or as blank/never). In a program you can compare it, for example "Ann Last Seen is more than 2 hours ago".

## Setup
A fresh install has **no cameras and no people** (the registration seeds number_of_people and number_of_cameras with 0), and the configuration page asks only two questions:
1. **number_of_people** and **number_of_cameras** -- enter how many and press Save.
2. The page then adds the boxes you need: a name for each person, and for each camera a name, type (`rtsp`, or `rtsps`/`wyze` for a Wyze Cam v3), host/IP address, user, password, and optional port and stream boxes. Fill them in and Save again. Nodes appear immediately.
3. Press **Test Capture** on a camera node to confirm the connection.
4. Enroll each person: stand alone in front of the camera and press **Capture Enrollment Sample** on that person's node, 5-10 times with varied angles.
5. Watch **Face Similarity x1000** on a person's node while they walk past a camera and adjust `face_match_threshold` if you see misses or false matches.

Changing a number later adds or removes boxes; lowering it removes the last people/cameras and their nodes (saved face fingerprints stay, matched by name). Port and stream are ordinary boxes for every camera: leave them blank to use the default for the camera type (`rtsp` 554 / `stream2`, `rtsps` and `wyze` 322 / `stream0`), or type the values your camera uses. Advanced settings (timings, motion, detector confidence) are not shown but still work if you add them by hand -- see `POLYGLOT_CONFIG.md`.

## Camera names on the people
Each person's **Last Camera** holds the camera's slot number (1-5; 0 = none yet) and IoX shows the name for that number. The plugin sends the current camera names to IoX whenever the configuration changes, before the person nodes are added, so the names are right after a restart too. If you rename a camera while the plugin is running, anyone whose Last Camera is that camera blinks to *None* and back about a second and a half later so the screen picks up the new name (programs that trigger on Last Camera will see that blink). Names are limited to 32 characters and characters IoX rejects (such as apostrophes) are removed. Two cameras given the same name cannot be told apart in Last Camera.

## How recognition works
YuNet returns each face's box and five landmarks (eyes, nose, mouth corners). The landmarks are used to warp the face onto SFace's standard 112x112 template; SFace turns that crop into a 128-number embedding. Two faces are the same person when the cosine similarity of their embeddings is at least the match threshold (0.363 is the OpenCV Zoo's documented value for this model). **Match Strength** is a convenience 0-100 figure with 50 exactly at the threshold -- not a calibrated probability.

## Requirements and installation
Use the eisy-ui integrated plugin environment with current UDI-managed UDX updates. Python 3.12 is the tested baseline; package names follow the running interpreter. Runtime packages: `py312-numpy`, `py312-pillow`, `py312-opencv-python-headless`, `ffmpeg`, and `onnxruntime` (API 1.26 or newer). The bundled native bridges were built against ONNX Runtime 1.27.0; load compatibility is checked at startup. If rebuilding is needed, use **Configuration > Install Dev. Packages** in eisy-ui and restart. ONNX Runtime headers must also be available. No plugin script installs or upgrades system packages. `requirements.txt` installs the UDI Python interface only. Both models are bundled and verified against pinned SHA-256 hashes; startup can recover missing or corrupt models via HTTPS.

Publish with `launcher.py` as the Python entry point. Publication metadata is managed by eisy-ui and is not included in this source archive.

## Privacy
Enrollment embeddings are sensitive biometric data and are stored with owner-only permissions. Test Capture verifies a frame without saving a photograph. Existing test images from earlier versions may remain in `/tmp`; remove them manually if appropriate. Camera credentials can still be visible to privileged local process inspection through FFmpeg arguments. Protect backups and restrict access to the hub. Optional go2rtc API defaults to localhost in the example; existing configurations are not overwritten.

## Layout
* `launcher.py` -- the process entry point: installs credential masking in the log, then runs the generated `main.py`.
* `plugin.py` / `main.py` -- generated controller and bootstrap (thin).
* `config_adapter.py` -- the count-driven configuration page: which fields exist, and turning them into the settings the engine reads.
* `face_engine.py` -- the camera / recognition engine (persistent FFmpeg streams, motion detection, YuNet + SFace recognition, enrollment, presence tracking, Last Seen timestamps, camera names for Last Camera).
* `camera_node.py`, `person_node.py` -- the two device node classes.
* `sface_ort.py` / `yunet_ort.py` -- SFace embeddings + alignment + matching; YuNet detection with landmarks.
* `native/`, `bin/`, `tools/` -- the two native ONNX Runtime bridges and their build scripts.
* `runtime_check.py` -- dependency preflight, model download/verification, credential-masking log filter, controller drivers.
* `POLYGLOT_CONFIG.md` -- the help text shown on the configuration page.
* `install_deps.sh`, `dependency_check.py` -- read-only dependency verification and standalone report.
* `CHANGELOG.md` -- release history.

## Upgrading
* **From the dlib versions (0.1.x-0.4.x):** re-enroll everyone; their samples cannot be converted.
* **From 0.5.x/0.6.x:** the page is now count-driven. Existing person and camera fields are kept and the counts are worked out from them; unused settings at their defaults are tidied away. Property `FACE_DIST` became `FACE_SIM`, so programs written against the 0.4.x plugin must be re-pointed.
* **From 0.7.x:** a person's Last Camera property id changed from `LAST_CAMERA` (a number) to `LAST_CAM_NAME` (a named value). Programs that used the old property must be re-pointed; it shows *None* until the person is next recognised. The controller's own Last Camera is unchanged.
* **From 0.8.x:** person nodes gain one new property, **Last Seen** (`LAST_SEEN`). Nothing existing changes and no programs need editing. Restart the plugin after updating so IoX picks up the new property; Last Seen holds 0 until each person is next recognised. To go back to 0.8.3, restore the backup archive and restart.

## Measured on the eisy (Celeron N5105)
About 65 ms per frame for YuNet and about 120 ms per face for alignment + SFace, single-threaded; roughly 0.2 s per recognized frame including JPEG decoding.

## Status
Validated on the eisy with the real YuNet + SFace pipeline on public sample photos (same face under blur/rotation/rescale/JPEG/brightness changes scored cosine 0.63-0.98, different people 0.13-0.17, threshold 0.363) and live on a Wyze Cam v3 stream. Expect to tune the match threshold and enroll several samples per person. Camera names on Last Camera (0.8.0) and the Last Seen timestamp (0.9.0) are covered by unit tests; confirm on the hub that eisy-ui shows Last Seen as a readable date/time.


## License
See `LICENSE` and `THIRD_PARTY_NOTICES.md`.

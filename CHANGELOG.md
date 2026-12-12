# Changelog

## 0.9.2
- UDI-managed runtime dependencies; no privileged package changes.
- Private enrollment storage and no retained Test Capture images.
- Local-only example go2rtc API, repository hygiene and documentation.
- Recognition and IoX profile unchanged.

## 0.9.1
- Previous tested release; live status reset on restart.

## Earlier development history

# Face Recognition PG3x - v0.3.0 TEST

## v0.3.0 targeted face detection and enrollment priority

- Replaces the repeated whole-frame HOG upsample=2 retry with a motion-guided magnified crop.
- Tracks the centroid of recent motion and biases the focused scan upward toward the person's face.
- Falls back to a center crop when there is no recent motion.
- Enrollment scans the focused region first and uses a normal full-frame pass only as a safety net; it no longer runs the costly global upsample=2 retry during enrollment.
- Keeps enrollment requests alive for 30 seconds and repeatedly processes the newest frames until exactly one face is found.
- Multiple button presses for the same person/camera replace the previous request instead of stacking enrollment windows.
- Adds explicit `Enrollment attempt N ...` and `Enrollment sample ... saved` log lines.
- Preserves the v0.2.8 Wyze/RTSP transport hardening and existing face database.

## v0.2.8 camera/enrollment hardening

- Wyze camera connections now respect the configured port and can automatically try the alternate 322/RTSPS or 554/RTSP endpoint when the configured endpoint fails.
- Repeated persistent-stream failures on any RTSP-family camera now enter a controlled snapshot fallback (default 600 seconds) rather than reconnecting indefinitely.
- Enrollment automatically uses the sole enabled camera if `enroll_camera` points to a disabled camera; ambiguous multi-camera setups still require an explicit selection.
- The expensive enhanced HOG retry is bounded to a configurable maximum image width (default 1280). This specifically addresses the roughly seven-second enhanced scans observed with the 1080p Garage camera on the N5105 eISY.
- Normal detection and the existing 30-second enrollment window remain unchanged.

## v0.2.8 adaptive distance face detection

- Retains the persistent RTSP/RTSPS camera stream from v0.2.6.
- Runs the normal HOG face detector first at upsample 1.
- If no face is found, performs a higher-resolution upsample 2 retry, throttled to once every 5 seconds per camera during normal operation.
- Enrollment requests may use the enhanced retry immediately so sample capture remains responsive.
- The retry parameters are configurable as `face_detection_upsample`, `face_detection_retry_upsample`, and `face_detection_retry_sec`.
- This targets the observed case where enrolled faces match correctly when detected, but the detector often reports zero faces at normal sitting distance.

## v0.2.8 persistent-stream hardening

- Keeps one persistent FFmpeg RTSP/RTSPS process and one live camera socket open per enabled camera.
- Captures JPEGs from that already-open live stream instead of reconnecting for normal sampling, Test Capture, or enrollment.
- Recognition remains rate-limited by the configured idle/active sampling intervals; the continuous network stream does not mean continuous face recognition.
- Adds a 10-second pipe-data watchdog so a half-open RTSP/RTSPS session cannot block a camera worker forever.
- Moves persistent FFmpeg stderr to a bounded temporary file, preventing an unread stderr pipe from eventually stalling a long-running stream.
- Closes FFmpeg stdout/stderr resources cleanly on recycle/shutdown.
- Treats a single transient reconnect as INFO; repeated failures remain WARNING-level.
- Retains automatic reconnect backoff, stale-frame health monitoring, credential redaction, and Wyze snapshot fallback.
- Corrects the main runtime VERSION string to 0.2.8.

## v0.2.8 recognition-latency fix

- Recognition queue now keeps only the newest pending frame for each camera.
- Older unprocessed frames are replaced instead of accumulating behind ~1.5-second HOG face analysis.
- Enrollment discards stale pending analysis data before starting its 30-second window.
- This prevents a person from appearing in front of the camera during enrollment but not being analyzed until after the enrollment timeout.
- Camera streaming and FFmpeg behavior are unchanged from v0.2.2.

## v0.2.2 FreeBSD FFmpeg compatibility fix

- Removed the unsupported FFmpeg `-rw_timeout` input option from both persistent and one-shot RTSP/RTSPS capture paths.
- Capture process timeout protection remains on bounded one-shot captures through Python `subprocess.run(..., timeout=10)`.
- Adaptive Wyze persistent-to-snapshot fallback, reconnect backoff, health telemetry, enrollment priority, and credential redaction remain enabled.

Local face recognition node server for Universal Devices eISY / PG3x.

Initial design targets:
- 1-5 simultaneous cameras
- Native RTSP cameras (Tapo C110 reference camera)
- Native Wyze Cam v3 RTSPS plus optional legacy go2rtc
- Up to 10 enrolled people
- Multiple faces per frame
- Known and unknown face events
- Motion/no-usable-face event
- Per-person presence, arrival, last camera, match strength and raw face distance
- Shared single recognition queue to limit eISY CPU load
- Local face-encoding storage
- Optional local unknown snapshots with retention

This is intentionally a benchmark/proof-of-concept build. It is not for door unlocking, life-safety, or security-critical decisions.

See CONFIG.md and INSTALL_TEST.md.


## v0.2.2

- Adds adaptive Wyze transport recovery. Native Wyze RTSPS first attempts the persistent FFmpeg stream introduced in v0.2.0.
- If the persistent process terminates before producing usable frames twice, the camera automatically switches to controlled one-shot snapshot capture for 120 seconds, then retries persistent mode.
- Snapshot fallback is rate limited (minimum 3 seconds normally, 1.5 seconds during enrollment) and retains exponential failure backoff to avoid the rapid reconnect storm seen in v0.1.8.
- Persistent FFmpeg failures now capture and sanitize stderr more reliably so future logs show the actual transport/decoder error instead of only `FFmpeg stream ended`.
- Test Capture waits up to 15 seconds for a fresh worker frame so it can survive the automatic persistent-to-snapshot transition.


- Replaced per-frame RTSP/RTSPS FFmpeg launches with one persistent FFmpeg stream per enabled camera.
- Added automatic reconnect backoff: 2, 5, 10, 20, then 30 seconds.
- Added camera health drivers: Consecutive Failures, Last Success Age sec, and Reconnect Delay sec.
- Test Capture now reuses the persistent camera stream instead of opening a second connection.
- Enrollment keeps the selected camera at the active sampling rate for the full 30-second enrollment window.
- Repeated identical stream failures are summarized instead of logged on every retry.
- Added logging filters that redact camera usernames/passwords and credentials embedded in RTSP/RTSPS URLs.
- Corrected version strings across the package.


## eISY recognition package
For eISY/FreeBSD testing, install the UDI-approved package:

```sh
sudo pkg install py311-face_recognition
```

The FreeBSD package declares Pillow, dlib, face_recognition_models, NumPy and Click as runtime dependencies, so they should be installed automatically with it. The plugin intentionally does not modify FreeBSD repositories or install OS packages on its own.


## v0.1.8 configuration-page fix
PG3 custom parameters are now seeded into the PG3 database on first run. Existing values are preserved; only missing keys receive defaults. This causes Camera 1-5, person slots, recognition tuning, and optional go2rtc settings to appear as editable fields on the PG3 Configuration page.


## v0.1.8

- Added native Wyze Cam v3 RTSPS support.
- Wyze preset uses port 322 and stream0.
- Added generic RTSPS camera support.
- Automatically URL-encodes RTSP/RTSPS credentials.
- Prevents camera credentials from being exposed in FFmpeg error logs.
- Retains go2rtc only as an optional legacy source.
- Standard RTSP support for cameras such as the Tapo C110 remains unchanged.


## v0.1.8

- Fixed camera workers not being started for newly enabled/reloaded cameras.
- Discover/reload now ensures enabled camera workers are running.
- Test Capture now performs a direct asynchronous FFmpeg capture rather than
  waiting for the normal camera polling loop.
- Added explicit Test Capture start/success/failure/timeout logging.
- Successful test captures are written to `/tmp/face_recognition_test_camN.jpg`.
- Enrollment now explicitly starts the selected camera worker and reports that
  it waits up to 30 seconds for exactly one visible face.


## v0.1.9

- Fixed PG3x startup/configuration timing where the controller could start before
  saved custom parameters arrived, leaving `cam1`/person nodes absent from the
  live node-server map.
- Every non-empty configuration update now reloads runtime configuration,
  creates any missing enabled-camera and named-person nodes, ensures workers are
  running, and refreshes controller counts.
- Node creation is idempotent so repeated parameter updates do not create
  duplicate live node objects.
- Added `Camera node active` and `Person node active` log messages for validation.

## v0.2.8 recognition/event fixes
- Arrival Event is now latched for `event_reset_sec`; subsequent recognized frames no longer clear it immediately.
- A person whose Present state timed out is treated as a new arrival on the next recognized frame.
- Unknown-face logs now include the nearest enrolled person and face distance for tuning.
- New-install default `face_tolerance` is 0.55. Existing PG3 configurations retain their saved value; change 0.48 to 0.55 manually when upgrading if desired.
- The destructive enrollment command is labeled `DELETE ALL FACE SAMPLES`.


### 0.2.8
- Adds a fresh-frame watchdog. Camera Online is no longer trusted solely because FFmpeg is still running.
- If a camera produces no JPEG for `stale_frame_timeout_sec` (default 15 seconds), the camera is marked offline and FFmpeg is recycled automatically.
- Logs the effective face tolerance, presence timeout, and stale-frame timeout whenever configuration is loaded.
- New-install face tolerance default is 0.60. Existing saved settings remain preserved by PG3.
## 0.3.0 YuNet detector
Version 0.3.0 replaces dlib/HOG as the normal face detector with OpenCV FaceDetectorYN (YuNet). HOG remains only as an explicit/failure fallback. Existing enrollment encodings are preserved; identification still uses the proven dlib/face_recognition encodings.

Default detector parameters: `face_detector=yunet`, `yunet_score_threshold=0.65`, `yunet_nms_threshold=0.30`, `yunet_max_width=960`.

## 0.3.1 native ONNX Runtime YuNet
0.3.1 bypasses OpenCV DNN/ONNX entirely on eISY. OpenCV 4.13 remains responsible only for image conversion/resize. YuNet inference runs through the FreeBSD `onnxruntime` shared library using `bin/libyunet_ort.so`, built from `native/yunet_ort.cpp`. Existing dlib/face_recognition enrollment encodings and matching are unchanged.

For Local PG3x development installs, `install.sh` is not invoked. Install `py311-opencv-python-headless` and `onnxruntime` with pkg, ensure `data/face_detection_yunet_2023mar.onnx` exists, then run `sh tools/build_yunet_ort_freebsd.sh` before starting the node server.


## 0.3.2 motion detector diagnostic/fix
The original motion detector used only the mean grayscale difference across a 64x36 downsample of the entire camera frame. In a wide garage view, a walking person can occupy too little of that frame to push the global mean above `motion_threshold=8.0`. Version 0.3.2 keeps that trigger and also declares motion when at least `motion_changed_pct_threshold=2.5` percent of pixels change by `motion_pixel_threshold=12` grayscale levels.

A throttled `MOTION DIAG` log line reports the mean score, changed-pixel percentage, thresholds, trigger source (`mean`, `pixels`, or `none`), and remaining active-window time. Defaults are `motion_pixel_threshold=12`, `motion_changed_pct_threshold=2.5`, and `motion_diag_log_sec=2.0`. These may be overridden in PG3 custom parameters if field testing requires tuning.

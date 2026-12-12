# Face Recognition - setup

Local face recognition from your IP cameras. Everything runs on this eisy: faces are found by the **YuNet** detector and identified by the **SFace** recognizer. Only numeric face "fingerprints" are stored, never photographs of the people you enroll.

## Step 1 - tell the plugin how many
Fill in the two boxes below and press **Save**:

| Field | What to enter |
|---|---|
| **number_of_people** | How many people should be recognised (0 to 10). |
| **number_of_cameras** | How many cameras to watch (0 to 5). |

## Step 2 - fill in the boxes that appear
As soon as you save, the page adds the boxes you need. Fill them in and press **Save** again.

**For each person**
* **person_N_name** - the person's name. Each name becomes a node with Present/Away, Detected and Arrival flags you can use in programs. Leave a name blank to have no person in that slot.

**For each camera**
* **camera_N_name** - the name shown for the camera's node.
* **camera_N_type** - `rtsp` for most cameras (Tapo, Reolink, Hikvision...), `rtsps` or `wyze` for a Wyze Cam v3 with RTSP turned on in the Wyze app.
* **camera_N_host** - the camera's IP address, for example `192.168.1.50`. Give the camera a DHCP reservation so it never changes. A camera with no host stays off.
* **camera_N_port** - the camera's RTSP port. **Leave blank** to use the default for the camera type (`rtsp`: 554, `rtsps`/`wyze`: 322). Type a number only if your camera uses a different one.
* **camera_N_stream** - the stream path, such as `stream0`, `stream1` or `stream2`. **Leave blank** to use the default for the camera type (`rtsp`: `stream2`, `rtsps`/`wyze`: `stream0`). Whatever you type is used exactly as typed.
* **camera_N_user / camera_N_password** - the camera's RTSP account. For a Tapo this is the separate *Camera Account* you create in the Tapo app, not your cloud login. The password is shown on this page, but it is masked in the plugin's logs.

Port and stream are yours to set: they start blank, and once you type a value it is kept (changing the camera type later will not overwrite it).

Changing a number later adds or removes boxes. Lowering it removes the last people/cameras **and their nodes**; their saved face fingerprints are kept, matched by name, so adding the same name back later works again.

## Step 3 - check the camera, then enroll faces
1. Press **Test Capture** on a camera node. The result appears as a notice at the top of this page.
2. Open a person's node and press **Capture Enrollment Sample** while **only that person** is in front of the camera. You have 30 seconds. Repeat 5-10 times with slightly different head angles and lighting.
3. Walk past the camera and watch **Face Similarity x1000** on the person's node.

**DELETE ALL FACE SAMPLES** on a person's node removes that person's samples. Samples are matched by **name**, so renaming a person means enrolling them again.

## Everyday settings
* **face_match_threshold** (0.363) - how similar a face must be to count as a person. Higher = stricter (fewer wrong matches, more misses).
* **presence_timeout_sec** (180) - seconds without seeing someone before they show as Away.
* **arrival_absence_sec** (900) - how long someone must have been away for their next sighting to count as an Arrival.
* **enroll_camera** - appears when you have 2 or more cameras: the camera number used for enrolling (1 = the first).

## Notices
Problems appear as notices at the top of this page: a number out of range, a camera with no host, a duplicate name, missing runtime packages (run `sh install_deps.sh` from the plugin folder, then restart), and Test Capture / enrollment results.

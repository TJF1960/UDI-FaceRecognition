"""Camera node: one per enabled camera. The engine (face_engine.FaceEngine) writes its drivers."""
import udi_interface

LOGGER = udi_interface.LOGGER


class CameraNode(udi_interface.Node):
    id = "camera"

    drivers = [
        {"driver": "ST", "value": 0, "uom": 25, "name": "Camera Online"},
        {"driver": "MOTION", "value": 0, "uom": 25, "name": "Motion"},
        {"driver": "FACE_SEEN", "value": 0, "uom": 25, "name": "Face Detected"},
        {"driver": "KNOWN_FACES", "value": 0, "uom": 56, "name": "Known Faces"},
        {"driver": "UNKNOWN_FACES", "value": 0, "uom": 56, "name": "Unknown Faces"},
        {"driver": "FACE_COUNT", "value": 0, "uom": 56, "name": "Faces"},
        {"driver": "LAST_SLOT", "value": 0, "uom": 56, "name": "Last Person Slot"},
        {"driver": "MATCH_PCT", "value": 0, "uom": 51, "name": "Match Strength"},
        {"driver": "PROC_MS", "value": 0, "uom": 42, "name": "Process Time ms"},
        {"driver": "MOTION_NOFACE", "value": 0, "uom": 25, "name": "Motion / No Face"},
        {"driver": "UNKNOWN_EVT", "value": 0, "uom": 25, "name": "Unknown Event"},
        {"driver": "FAILURES", "value": 0, "uom": 56, "name": "Consecutive Failures"},
        {"driver": "LAST_OK_AGE", "value": 0, "uom": 58, "name": "Last Success Age sec"},
        {"driver": "RECONNECT_S", "value": 0, "uom": 58, "name": "Reconnect Delay sec"},
    ]

    def __init__(self, poly, primary, address, name, controller=None, camera_index=0):
        super().__init__(poly, primary, address, name)
        self.controller_ref = controller
        self.camera_index = camera_index

    def query(self, command=None):
        self.reportDrivers()
        return True

    def test_capture(self, command=None):
        if self.controller_ref:
            self.controller_ref.request_test_capture(self.camera_index)
        return True

    commands = {
        "QUERY": query,
        "TESTCAP": test_capture,
    }

"""Person node: one per configured person_N_name. The engine (face_engine.FaceEngine) writes its drivers.

LAST_CAM_NAME (shown as "Last Camera") is a named value: the driver holds the camera's slot number (0 = none yet,
1..5) and the FR_CAMERA editor, which the engine rewrites from the live camera names, turns it into the name.

LAST_SEEN (shown as "Last Seen") is a Unix timestamp (UOM 151, seconds since 1970 UTC) that the engine sets to the
current time on every recognised sighting of this person; 0 means never seen yet.
"""
import udi_interface

LOGGER = udi_interface.LOGGER


class PersonNode(udi_interface.Node):
    id = "person"

    drivers = [
        {"driver": "ST", "value": 0, "uom": 25, "name": "Present"},
        {"driver": "LAST_SEEN", "value": 0, "uom": 151, "name": "Last Seen"},
        {"driver": "DETECT_EVT", "value": 0, "uom": 25, "name": "Detected Event"},
        {"driver": "MATCH_PCT", "value": 0, "uom": 51, "name": "Match Strength"},
        {"driver": "LAST_CAM_NAME", "value": 0, "uom": 25, "name": "Last Camera"},
        {"driver": "ARRIVAL_EVT", "value": 0, "uom": 25, "name": "Arrival Event"},
        {"driver": "ENROLL_COUNT", "value": 0, "uom": 56, "name": "Enrollment Samples"},
        {"driver": "FACE_SIM", "value": 0, "uom": 56, "name": "Face Similarity x1000"},
    ]

    def __init__(self, poly, primary, address, name, controller=None, person_slot=0):
        super().__init__(poly, primary, address, name)
        self.controller_ref = controller
        self.person_slot = person_slot

    def query(self, command=None):
        self.reportDrivers()
        return True

    def enroll(self, command=None):
        if self.controller_ref:
            self.controller_ref.request_enrollment(self.person_slot)
        return True

    def clear_enrollment(self, command=None):
        if self.controller_ref:
            self.controller_ref.clear_enrollment(self.person_slot)
        return True

    commands = {
        "QUERY": query,
        "ENROLL": enroll,
        "CLRENR": clear_enrollment,
    }

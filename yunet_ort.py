import ctypes
import threading
from pathlib import Path

import cv2
import numpy as np


class NativeYuNet:
    """YuNet inference through a tiny native ONNX Runtime bridge.

    OpenCV is used only for image resize/color handling. ONNX parsing/inference
    is performed by the system libonnxruntime, avoiding OpenCV DNN/Protobuf.
    """

    def __init__(self, model_path, bridge_path, threads=1):
        self.model_path = str(model_path)
        self.bridge_path = str(bridge_path)
        self._lock = threading.Lock()
        self._lib = ctypes.CDLL(self.bridge_path)

        self._lib.yunet_create.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t
        ]
        self._lib.yunet_create.restype = ctypes.c_void_p
        self._lib.yunet_detect.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        self._lib.yunet_detect.restype = ctypes.c_int
        self._lib.yunet_destroy.argtypes = [ctypes.c_void_p]
        self._lib.yunet_destroy.restype = None
        self._lib.yunet_version.argtypes = []
        self._lib.yunet_version.restype = ctypes.c_char_p

        err = ctypes.create_string_buffer(1024)
        self._handle = self._lib.yunet_create(
            self.model_path.encode("utf-8"), max(1, int(threads)), err, len(err)
        )
        if not self._handle:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "unable to create YuNet ONNX Runtime session")

    @property
    def runtime_version(self):
        value = self._lib.yunet_version()
        return value.decode("utf-8", "replace") if value else "unknown"

    def close(self):
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.yunet_destroy(handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def detect(self, rgb_image, score_threshold=0.65, nms_threshold=0.30, top_k=5000):
        """Boxes only: (locations as (top,right,bottom,left), scores, detail)."""
        faces, detail = self.detect_faces(rgb_image, score_threshold, nms_threshold, top_k)
        return [f["box"] for f in faces], [f["score"] for f in faces], detail

    def detect_faces(self, rgb_image, score_threshold=0.65, nms_threshold=0.30, top_k=5000):
        """Faces with landmarks: ([{"box": (top,right,bottom,left), "landmarks": 5x2 float32, "score": float}], detail).

        Landmark order (YuNet): image-left eye, image-right eye, nose tip, image-left mouth corner, image-right
        mouth corner -- full-image pixel coordinates.
        """
        if self._handle is None:
            raise RuntimeError("YuNet runtime is closed")

        h, w = rgb_image.shape[:2]
        if h < 1 or w < 1:
            return [], "ort-yunet empty"

        # The 2023mar model has a fixed 640x640 NCHW input. Preserve aspect
        # ratio, place image at top-left, and pad only bottom/right. This mirrors
        # FaceDetectorYN's padding behavior while keeping coordinates simple.
        input_size = 640
        scale = min(input_size / float(w), input_size / float(h))
        rw = max(1, min(input_size, int(round(w * scale))))
        rh = max(1, min(input_size, int(round(h * scale))))
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        if rw != w or rh != h:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            resized = cv2.resize(bgr, (rw, rh), interpolation=interp)
        else:
            resized = bgr
        canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        canvas[:rh, :rw] = resized
        canvas = np.ascontiguousarray(canvas)

        max_faces = 64
        output = np.zeros((max_faces, 15), dtype=np.float32)
        err = ctypes.create_string_buffer(1024)
        ptr = canvas.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        out_ptr = output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        with self._lock:
            count = self._lib.yunet_detect(
                self._handle, ptr, input_size, input_size,
                float(score_threshold), float(nms_threshold), int(top_k),
                out_ptr, max_faces, err, len(err)
            )
        if count < 0:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "YuNet inference failed")

        inv = 1.0 / scale
        faces = []
        for row in output[:count]:
            x, y, fw, fh = [float(v) for v in row[:4]]
            left = max(0, int(round(x * inv)))
            top = max(0, int(round(y * inv)))
            right = min(w, int(round((x + fw) * inv)))
            bottom = min(h, int(round((y + fh) * inv)))
            if right > left and bottom > top:
                landmarks = (np.asarray(row[4:14], dtype=np.float32).reshape(5, 2) * inv).astype(np.float32)
                faces.append({"box": (top, right, bottom, left), "landmarks": landmarks, "score": float(row[14])})

        detail = f"ort-yunet 640x640 src={w}x{h} scaled={rw}x{rh} score={score_threshold:.2f}"
        return faces, detail

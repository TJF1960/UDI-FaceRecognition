"""SFace face embeddings through a tiny native ONNX Runtime bridge (replaces dlib / face_recognition).

Pipeline (same as OpenCV's FaceRecognizerSF, without OpenCV DNN):
  YuNet box + 5 landmarks -> similarity transform onto the 112x112 SFace template -> SFace ONNX -> 128-d embedding.
Two faces are the same person when the cosine similarity of their (L2-normalised) embeddings is >= ~0.363
(OpenCV Zoo's documented threshold for face_recognition_sface_2021dec.onnx).

Image arrays here are RGB uint8 (HxWx3). The model takes RGB 0..255 floats, NCHW, no mean/scale.
"""
import ctypes
import threading

import cv2
import numpy as np

SFACE_SIZE = 112
EMBEDDING_DIM = 128
DEFAULT_THRESHOLD = 0.363   # cosine similarity; OpenCV Zoo's recommended "same person" threshold

# Standard 5-point template for a 112x112 aligned face, in YuNet landmark order:
# image-left eye (subject's right), image-right eye, nose tip, image-left mouth corner, image-right mouth corner.
TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float64)


def similarity_transform(src, dst):
    """Least-squares similarity transform (rotation + uniform scale + translation), Umeyama's method.

    src, dst: (N,2) point sets. Returns a 2x3 matrix M with dst ~= M @ [x, y, 1].
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    var_src = float((src_c ** 2).sum() / n)
    if var_src <= 1e-12:
        raise ValueError("degenerate landmarks")
    cov = dst_c.T @ src_c / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float((s * d).sum() / var_src)
    trans = dst_mean - scale * (rot @ src_mean)
    return np.hstack([scale * rot, trans.reshape(2, 1)])


def align_face(rgb_image, landmarks):
    """Warp the face to the 112x112 SFace template. landmarks: (5,2) in full-image pixel coordinates."""
    lm = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    m = similarity_transform(lm, TEMPLATE)
    return cv2.warpAffine(
        np.ascontiguousarray(rgb_image), m.astype(np.float64), (SFACE_SIZE, SFACE_SIZE),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )


def normalize(vec):
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def best_similarity(embedding, gallery):
    """Highest cosine similarity of `embedding` against a list/array of enrolled embeddings (all L2-normalised)."""
    if gallery is None or len(gallery) == 0:
        return -1.0
    g = np.asarray(gallery, dtype=np.float32)
    # Re-normalise defensively: stored samples are normalised on save, but never trust a file on disk.
    norms = np.linalg.norm(g, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    g = g / norms
    return float(np.max(g @ normalize(embedding)))


def match_strength(similarity, threshold=DEFAULT_THRESHOLD):
    """User-facing 0..100 figure, NOT a calibrated probability: 50 sits exactly at the match threshold,
    100 is an identical embedding, 0 is cosine <= 0."""
    s = float(similarity)
    t = max(0.05, min(0.95, float(threshold)))
    if s >= t:
        value = 50.0 + (s - t) / (1.0 - t) * 50.0
    else:
        value = max(0.0, s) / t * 50.0
    return int(max(0, min(100, round(value))))


class NativeSFace:
    """SFace inference via libsface_ort.so (system libonnxruntime). Thread-safe (calls are serialised)."""

    def __init__(self, model_path, bridge_path, threads=1):
        self.model_path = str(model_path)
        self.bridge_path = str(bridge_path)
        self._lock = threading.Lock()
        self._lib = ctypes.CDLL(self.bridge_path)
        self._lib.sface_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        self._lib.sface_create.restype = ctypes.c_void_p
        self._lib.sface_embed.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t,
        ]
        self._lib.sface_embed.restype = ctypes.c_int
        self._lib.sface_destroy.argtypes = [ctypes.c_void_p]
        self._lib.sface_destroy.restype = None
        self._lib.sface_version.argtypes = []
        self._lib.sface_version.restype = ctypes.c_char_p
        err = ctypes.create_string_buffer(1024)
        self._handle = self._lib.sface_create(self.model_path.encode("utf-8"), max(1, int(threads)), err, len(err))
        if not self._handle:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "unable to create SFace ONNX Runtime session")

    @property
    def runtime_version(self):
        value = self._lib.sface_version()
        return value.decode("utf-8", "replace") if value else "unknown"

    def close(self):
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.sface_destroy(handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def embed_aligned(self, aligned_rgb):
        """L2-normalised 128-d embedding of an already-aligned 112x112 RGB face."""
        if self._handle is None:
            raise RuntimeError("SFace runtime is closed")
        if aligned_rgb.shape[0] != SFACE_SIZE or aligned_rgb.shape[1] != SFACE_SIZE:
            raise ValueError("aligned face must be 112x112")
        blob = np.ascontiguousarray(aligned_rgb.astype(np.float32).transpose(2, 0, 1))
        out = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        err = ctypes.create_string_buffer(1024)
        with self._lock:
            n = self._lib.sface_embed(
                self._handle, blob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), SFACE_SIZE, SFACE_SIZE,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), EMBEDDING_DIM, err, len(err),
            )
        if n < 0:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "SFace inference failed")
        if n != EMBEDDING_DIM:
            raise RuntimeError("SFace returned %d values, expected %d" % (n, EMBEDDING_DIM))
        return normalize(out)

    def embed(self, rgb_image, landmarks):
        """Align `landmarks` (5x2, full-image pixels) and return the face's normalised embedding."""
        return self.embed_aligned(align_face(rgb_image, landmarks))

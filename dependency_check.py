#!/usr/bin/env python3
"""Standalone dependency report for Face Recognition (0.5.0: ONNX YuNet + SFace; no dlib)."""
import hashlib
import ctypes
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def find_ffmpeg():
    for candidate in (shutil.which("ffmpeg"), "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def check_import(module, label):
    # child process: a bad native module must not kill this report
    result = subprocess.run(
        [sys.executable, "-c", f"import {module} as m; print(getattr(m,'__version__','installed'))"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode == 0:
        print(f"OK: {label}: {result.stdout.strip()}")
        return True
    reason = (result.stderr or result.stdout).strip().splitlines()
    print(f"FAILED: {label}: {reason[-1] if reason else 'import failed (exit %d)' % result.returncode}")
    return False


root = Path(__file__).resolve().parent
ok = True
for module, label in [
    ("udi_interface", "Python module udi_interface"),
    ("numpy", "NumPy"),
    ("PIL", "Pillow"),
    ("cv2", "OpenCV image runtime"),
]:
    ok = check_import(module, label) and ok

for path, label in [
    (root / "data" / "face_detection_yunet_2023mar.onnx", "YuNet model"),
    (root / "data" / "face_recognition_sface_2021dec.onnx", "SFace model"),
]:
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == {"YuNet model": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", "SFace model": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"}[label]:
        print(f"OK: {label}: {path}")
    else:
        print(f"FAILED: {label} missing or checksum mismatch: {path}")
        ok = False

try:
    ctypes.CDLL("/usr/local/lib/libonnxruntime.so")
    print("OK: native ONNX Runtime shared library")
    _real = os.path.realpath("/usr/local/lib/libonnxruntime.so")
    _m = re.search(r"\.so\.(\d+)\.(\d+)", os.path.basename(_real))
    if _m and (int(_m.group(1)), int(_m.group(2))) < (1, 26):
        print(f"FAILED: ONNX Runtime {_m.group(1)}.{_m.group(2)} is older than 1.26 (the native bridges need 1.26+): install UDI-managed eISY updates")
        ok = False
    elif _m:
        print(f"OK: ONNX Runtime version {_m.group(1)}.{_m.group(2)} (1.26 or newer needed)")
except Exception as exc:
    print(f"FAILED: native ONNX Runtime: {exc}")
    ok = False

for name, label in [("libyunet_ort.so", "YuNet native bridge"), ("libsface_ort.so", "SFace native bridge")]:
    path = root / "bin" / name
    try:
        ctypes.CDLL(str(path))
        print(f"OK: {label}: {path}")
    except Exception as exc:
        print(f"FAILED: {label} ({path}): {exc}")
        print("        A bridge only loads against the ONNX Runtime it was built for. Rebuild it with "
              "Configuration > Install Dev. Packages in eisy-ui, then restart; the plugin rebuilds at startup.")
        ok = False

ffmpeg = find_ffmpeg()
if ffmpeg:
    print(f"OK: FFmpeg: {ffmpeg}")
else:
    print("FAILED: FFmpeg executable not found")
    ok = False

sys.exit(0 if ok else 1)

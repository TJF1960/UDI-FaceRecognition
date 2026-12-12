#!/bin/sh
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
mkdir -p "$ROOT/bin"
# OUT overrides the output file (the plugin builds to a temp name, load-tests it, then moves it into place).
OUT="${OUT:-$ROOT/bin/libyunet_ort.so}"
echo "Building native YuNet ONNX Runtime bridge..."
c++ -std=c++17 -O2 -fPIC -shared \
  -I/usr/local/include \
  "$ROOT/native/yunet_ort.cpp" \
  -L/usr/local/lib -Wl,-rpath,/usr/local/lib -lonnxruntime \
  -o "$OUT"
echo "Built: $OUT"

#!/bin/sh
# Rebuild the native SFace ONNX Runtime bridge. Needs: pkg onnxruntime (headers + libonnxruntime.so) and the
# FreeBSD base dev packages (FreeBSD-clibs-dev, FreeBSD-clang-dev). A prebuilt bin/libsface_ort.so ships with the plugin,
# but it only loads against the ONNX Runtime it was built for; the plugin rebuilds it by itself when that changes.
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
mkdir -p "$ROOT/bin"
# OUT overrides the output file (the plugin builds to a temp name, load-tests it, then moves it into place).
OUT="${OUT:-$ROOT/bin/libsface_ort.so}"
echo "Building native SFace ONNX Runtime bridge..."
c++ -std=c++17 -O2 -fPIC -shared \
  -I/usr/local/include \
  "$ROOT/native/sface_ort.cpp" \
  -L/usr/local/lib -Wl,-rpath,/usr/local/lib -lonnxruntime \
  -o "$OUT"
echo "Built: $OUT"

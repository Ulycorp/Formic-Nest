#!/usr/bin/env sh
# Linux / WSL / pod build of the native core (CPU + CUDA backend; the CUDA driver and NVRTC are loaded at runtime, so no
# CUDA toolkit is needed to build). Requires g++ >= 9 and an x86-64 CPU with AVX2/FMA/LZCNT.
# IEEE-exact arithmetic (no -ffast-math, no FMA contraction) to keep the numeric contract of the Windows build.
# FORMIC_SIMD_SCALAR=1: portable 8-lane emulation instead of AVX2 (addendum H1; reference of the ARM64 build), checked
# bit for bit against the AVX2 library by tools/test_simd_portable.py.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${FORMIC_BUILD_DIR:-$ROOT/build}"
mkdir -p "$OUT"
if [ "${FORMIC_SIMD_SCALAR:-0}" = "1" ]; then
  ARCH="-DFORMIC_SIMD_SCALAR"
else
  ARCH="-mavx2 -mfma -mlzcnt -mpopcnt"
fi
g++ -O3 -std=c++17 $ARCH -ffp-contract=off -fno-fast-math -fPIC -shared -pthread -DFORMIC_BUILD_DLL \
    "$ROOT/native/formic_core.cpp" -o "$OUT/libformic_core.so" -ldl
echo "core: $OUT/libformic_core.so"
# The V7 oracle (fcodec.py) compiles its own fe8c.c with gcc on first import on Linux; nothing to do here.

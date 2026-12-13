#!/usr/bin/env sh
# macOS (Apple Silicon, arm64) build of the native core: CPU backend with the portable 8-lane layer (native/simd8.h,
# addendum H1) + Metal backend (phase B: native/metal_backend.mm serves the CUDA host code's CudaApi table on Metal;
# kernels = MSL translations of the CUDA sources, native/metal/cu2msl.py -> native/metal/msl_gen.inc, compiled at run time
# by Metal.framework: no Xcode needed at run time). IEEE-exact arithmetic: no fast math, no FMA contraction
# (-ffp-contract=off), as in the Windows and Linux builds. First run on an Apple M3 on 2026-11-30.
# FORMIC_NO_METAL=1: CPU-only library (no Metal backend).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${FORMIC_BUILD_DIR:-$ROOT/build}"
mkdir -p "$OUT"
ARCH="${FORMIC_MAC_ARCH:-arm64}"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
FLAGS="-O3 -std=c++17 -arch $ARCH -ffp-contract=off -fno-fast-math -fPIC -pthread -DFORMIC_BUILD_DLL -Wno-unused-function"
if [ "${FORMIC_NO_METAL:-0}" = "1" ]; then
    clang++ $FLAGS -dynamiclib "$ROOT/native/formic_core.cpp" -o "$OUT/libformic_core.dylib"
    echo "core (CPU only): $OUT/libformic_core.dylib"
    exit 0
fi
# regenerate the MSL translations when the generator is runnable (the generated file is kept in the tree)
if "$PY" -c "import sys" 2>/dev/null; then "$PY" "$ROOT/native/metal/cu2msl.py"; fi
clang++ $FLAGS -DFORMIC_METAL -c "$ROOT/native/formic_core.cpp" -o "$OUT/formic_core.o"
clang++ $FLAGS -fobjc-arc -c "$ROOT/native/metal_backend.mm" -o "$OUT/metal_backend.o"
clang++ -arch "$ARCH" -dynamiclib -pthread "$OUT/formic_core.o" "$OUT/metal_backend.o" -o "$OUT/libformic_core.dylib" \
    -framework Metal -framework Foundation -framework IOKit -framework CoreFoundation
echo "core (CPU + Metal): $OUT/libformic_core.dylib"
# check: python -c "from formic import native; print(native.simd_name())"   -> emul8-arm64
# The V7 oracle (fcodec.py) compiles its own fe8c.c on first import; on macOS it needs the same clang.

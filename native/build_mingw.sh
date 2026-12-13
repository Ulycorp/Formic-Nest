#!/usr/bin/env sh
# Windows DLL of the native core cross-compiled from Linux / WSL with MinGW-w64 (posix threads), when MSVC is not available.
#   sh native/build_mingw.sh            -> build_mingw/formic_core.dll (self-contained: static libstdc++ / libgcc / winpthread)
# Same IEEE-exact flags as build.sh. -Wa,-muse-unaligned-vector-move: GCC does not realign the Win64 stack for 32-byte AVX
# spills (GCC bug 54412); the assembler turns aligned vector moves into unaligned ones (same results, no fault).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${FORMIC_BUILD_DIR:-$ROOT/build_mingw}"
mkdir -p "$OUT"
x86_64-w64-mingw32-g++-posix -O3 -std=c++17 -mavx2 -mfma -mlzcnt -mpopcnt -ffp-contract=off -fno-fast-math -Wa,-muse-unaligned-vector-move \
    -shared -DFORMIC_BUILD_DLL "$ROOT/native/formic_core.cpp" -o "$OUT/formic_core.dll" -static -static-libgcc -static-libstdc++ -lpthread
echo "core: $OUT/formic_core.dll"

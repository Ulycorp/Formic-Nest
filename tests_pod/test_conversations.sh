#!/bin/bash
# Pod test of the multi-conversation work (branch moteur-conversations): parking + N decoding states.
# Needs: the real package and its cache, a Python with the engine's dependencies, and the BASE engine tree (2e0a904) for the
# comparison. Every run reads prompts with the exact products (FORMIC_Q4_READ_TC=0), greedy.
#
#   NEW=/workspace/nest_dev_conv BASE=/workspace/nest_base PKG=/workspace/paquet CACHE=/workspace/cache PY=/workspace/venv/bin/python \
#   OUT=/workspace/conv_results bash tests_pod/test_conversations.sh
#
# Steps (each writes $OUT/<step>.json / .log):
#   0. build both libraries (into $OUT/lib_new, $OUT/lib_base)
#   1. park / unpark on the real model: bit identity of the continuation, size and time (30 000 positions)
#   2. reference: 8 conversations (2K..30K tokens, 4 turns, shared 2K system prefix), each run alone, BASE engine
#   3. the same, alone, NEW engine with its defaults (2 states + parking)          -> must equal 2 (single-conversation outputs)
#   4. interleaved (round robin), NEW, 2 states + parking                          -> must equal 2
#   5. interleaved, NEW, 4 states of 32 768 positions + parking                     -> must equal 2
#   6. interleaved, NEW, 2 states, parking to disk only (--park-gb 0.5 + dir)       -> must equal 2
#   7. interleaved, BASE (as before: conversations read again)                     -> must equal 2; shows what parking saves
set -u
: "${NEW:?}" "${BASE:?}" "${PKG:?}" "${CACHE:?}"; PY=${PY:-python3}; OUT=${OUT:-$PWD/conv_results}; mkdir -p "$OUT"
export FORMIC_Q4_READ_TC=0 FORMIC_FX_CACHE=1
T="$NEW/tests_pod"
echo "== 0. builds"; (cd "$NEW" && FORMIC_BUILD_DIR="$OUT/lib_new" sh native/build.sh) && (cd "$BASE" && FORMIC_BUILD_DIR="$OUT/lib_base" sh native/build.sh) || exit 1
LN="$OUT/lib_new/libformic_core.so"; LB="$OUT/lib_base/libformic_core.so"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv | tee "$OUT/gpu.txt"
echo "== 1. park / unpark on the real model"
FORMIC_NATIVE_LIB="$LN" "$PY" -B "$T/test_park.py" --pkg "$PKG" --cache "$CACHE" --n1 30000 --n2 1500 --gen 32 --out "$OUT/1_park.json" 2>&1 | tee "$OUT/1_park.log"
run() { local name=$1 root=$2 lib=$3; shift 3
  echo "== $name"; FORMIC_NATIVE_LIB="$lib" "$PY" -B "$T/conv_run.py" --root "$root" --pkg "$PKG" --cache "$CACHE" --out "$OUT/$name.json" "$@" 2>&1 | tee "$OUT/$name.log" | tail -3; }
run 2_alone_base "$BASE" "$LB" --mode alone --slot-ctx 32768
run 3_alone_new "$NEW" "$LN" --mode alone --slot-ctx 32768
run 4_inter_new_2 "$NEW" "$LN" --mode interleaved --slot-ctx 32768
run 5_inter_new_4 "$NEW" "$LN" --mode interleaved --slots 4 --slot-ctx 32768
mkdir -p "$OUT/park_dir"
run 6_inter_new_disk "$NEW" "$LN" --mode interleaved --slot-ctx 32768 --park-gb 0.5 --park-dir "$OUT/park_dir"
run 7_inter_base "$BASE" "$LB" --mode interleaved --slot-ctx 32768
echo "== compare"
"$PY" -B "$T/conv_compare.py" "$OUT"/2_alone_base.json "$OUT"/3_alone_new.json "$OUT"/4_inter_new_2.json "$OUT"/5_inter_new_4.json \
  "$OUT"/6_inter_new_disk.json "$OUT"/7_inter_base.json 2>&1 | tee "$OUT/compare.log"
echo "files left in the parking directory (expected 0 once the run closed): $(ls "$OUT/park_dir" | wc -l)"

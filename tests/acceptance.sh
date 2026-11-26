#!/usr/bin/env bash
# The acceptance runs on the real files, with every command and its output. Needs the model files of this
# machine (see docs/devlog.md); assay itself needs none of this to build or to pass --selftest.
# Paths come from tests/paths.local.env (copy tests/paths.example.env); the environment overrides it.
# Usage (Git Bash, from the repository root):  bash tests/acceptance.sh > tmp/out/acceptance.txt 2>&1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -f "$ROOT/tests/paths.local.env" ]; then
  while IFS='=' read -r k v; do
    case "$k" in ''|'#'*) continue ;; esac
    [ -z "${!k:-}" ] && export "$k=$v"
  done < "$ROOT/tests/paths.local.env"
fi
for k in ASSAY_BASE_HF ASSAY_ADAPTER ASSAY_SHIPPED ASSAY_STOCK ASSAY_SWEEP; do
  case "${!k:-/path/to/}" in /path/to/*) echo "set $k in tests/paths.local.env (see tests/paths.example.env)" >&2; exit 2 ;; esac
done
A=${ASSAY_EXE:-$ROOT/assay.exe}
S=$ASSAY_SWEEP
BASE=$ASSAY_BASE_HF
TRAINED=$ASSAY_ADAPTER
SHIPPED=$ASSAY_SHIPPED
STOCK=$ASSAY_STOCK
COMPLETE=$S/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf
OUT=$ROOT/tmp/out
mkdir -p "$OUT"

run() {  # print the command, run it, print its exit code and wall time
  echo
  echo "\$ assay $*"
  local t0=$(date +%s.%N)
  "$A" "$@"
  local rc=$?
  local t1=$(date +%s.%N)
  echo "[exit $rc, $(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f", b - a }') s]"
}
quiet() {  # the same, keeping only the last lines of the output
  local keep="$1"; shift
  echo
  echo "\$ assay $*   (last $keep lines)"
  local t0=$(date +%s.%N)
  "$A" "$@" > "$OUT/last.txt" 2>&1
  local rc=$?
  local t1=$(date +%s.%N)
  tail -n "$keep" "$OUT/last.txt"
  echo "[exit $rc, $(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f", b - a }') s]"
}

echo "=== assay --version"; "$A" --version

echo; echo "=== section 3, result 1 (oracle case 1): the shipped file, the trained adapter, the full-precision base"
run census --base $BASE --adapter $TRAINED --merged $SHIPPED

echo; echo "=== section 3, result 2: the complete file, the trained adapter, the full-precision base"
run census --base $BASE --adapter $TRAINED --merged $COMPLETE

echo; echo "=== section 3, result 3: gate"
quiet 2 gate --base $BASE --adapter $TRAINED --merged $COMPLETE --require 128
quiet 2 gate --base $BASE --adapter $TRAINED --merged $SHIPPED --require 128
quiet 2 gate --base $BASE --adapter $TRAINED --merged $COMPLETE
quiet 2 gate --base $BASE --adapter $TRAINED --merged $SHIPPED
quiet 2 gate --base $BASE --adapter $S/adapters/as_shipped_51_r32 --merged $SHIPPED

echo; echo "=== section 3, result 4: diff of the shipped and the complete file"
quiet 8 diff $SHIPPED $COMPLETE
head -3 "$OUT/last.txt"
"$A" diff $SHIPPED $COMPLETE --names different | sort > "$OUT/diff_different.txt"
"$A" census --base $BASE --adapter $TRAINED --merged $SHIPPED --names absent | sort > "$OUT/census_absent.txt"
echo "\$ assay diff SHIPPED COMPLETE --names different | sort > diff_different.txt        ($(wc -l < "$OUT/diff_different.txt") names)"
echo "\$ assay census ... --merged SHIPPED --names absent | sort > census_absent.txt      ($(wc -l < "$OUT/census_absent.txt") names)"
if cmp -s "$OUT/diff_different.txt" "$OUT/census_absent.txt"; then echo "cmp: the two lists are identical"; else echo "cmp: THE TWO LISTS DIFFER"; fi

echo; echo "=== section 3, result 5 (oracle case 8): the stock base-model GGUF as --merged"
run census --base $BASE --adapter $TRAINED --merged $STOCK

echo; echo "=== oracle cases 2 to 7"
echo "--- case 2: shipped, trained adapter, the stock GGUF as base"
run census --base $STOCK --adapter $TRAINED --merged $SHIPPED
echo "--- case 3: complete, trained adapter, the stock GGUF as base"
run census --base $STOCK --adapter $TRAINED --merged $COMPLETE
echo "--- case 4: shipped against the rank-4 cut (alpha 4, r 4: scale 1)"
run census --base $BASE --adapter $S/adapters/svd_r4 --merged $SHIPPED
echo "--- case 5: shipped against the sham adapter"
run census --base $BASE --adapter $S/adapters/sham_r4 --merged $SHIPPED
echo "--- case 6: shipped against the 51-matrix adapter"
run census --base $BASE --adapter $S/adapters/as_shipped_51_r32 --merged $SHIPPED
echo "--- case 7: shipped against the 77-matrix adapter"
run census --base $BASE --adapter $S/adapters/missing_77_r32 --merged $SHIPPED

echo; echo "=== three GGUF files, no name mapping (stock GGUF base, run-time GGUF adapter, merged GGUF)"
run census --base $STOCK --adapter $S/gguf/full_r32.gguf --merged $SHIPPED
quiet 12 census --base $STOCK --adapter $S/gguf/svd_r4.gguf --merged $SHIPPED
quiet 2 gate --base $STOCK --adapter $S/gguf/as_shipped_51_r32.gguf --merged $SHIPPED
quiet 2 gate --base $STOCK --adapter $S/gguf/full_r32.gguf --merged $COMPLETE

echo; echo "=== diff of the stock file and the shipped file (addendum: 427 against 442 tensors, 87 type differs)"
quiet 6 diff $STOCK $SHIPPED --bytes
head -3 "$OUT/last.txt"

echo; echo "=== acceptance test 4: info lists the tensor counts the reference scripts report"
for f in $SHIPPED $COMPLETE $STOCK $TRAINED $BASE $S/gguf/full_r32.gguf; do
  echo "\$ assay info $f --summary | grep ^tensors"
  "$A" info $f --summary | grep "^tensors"
done

echo; echo "=== every row instead of a sample (shipped file, three local GGUF files)"
quiet 14 census --base $STOCK --adapter $S/gguf/full_r32.gguf --merged $SHIPPED --rows all

echo; echo "=== the whole-file hash of the shipped file (the finding gives a30fe570...0d43)"
"$A" info $SHIPPED --summary --hash | grep "^sha256\|^read in"

echo; echo "=== selftest"
"$A" --selftest | tail -n 1

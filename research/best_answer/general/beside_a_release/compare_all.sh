#!/bin/bash
# compare_all.sh VERSION RESULTS: all three sets with the checkout VERSION, four
# processes of one thread, into the folder RESULTS, beside the answers of 0.36
# kept here. About 45 minutes. Then what differs, in RESULTS/summary.txt.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
VERSION=$(cd "$1" && pwd)
mkdir -p "$2"
OUT=$(cd "$2" && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$VERSION:$HERE"
cd "$VERSION"
python -c "import surpyval; print(surpyval.__file__)"
for set in new full ext; do
  case $set in
    new) script=run_solved.py ;;
    full) script=run.py ;;
    ext) script=run_more.py ;;
  esac
  gunzip -c "$HERE/results/${set}_v036.jsonl.gz" > "$OUT/${set}_v036_0"
  for shard in 0 1 2 3; do
    python "$HERE/$script" $shard 4 "$OUT/${set}_msays_$shard" &
  done
  wait
  echo "$set done"
done
for set in new full ext; do
  echo "#### $set"
  F=$set RESULTS="$OUT" python "$HERE/compare.py"
  for words in WORSE "new fails" "new refuses" SLOW moved "in one"; do
    F=$set RESULTS="$OUT" python "$HERE/compare.py" "$words" 60 |
      grep "^##\|#[0-9]" | cut -c1-400 || true
  done
done > "$OUT/summary.txt"

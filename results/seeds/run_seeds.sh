#!/bin/bash
# Exploratory extra seeds (2026-11-27): same arguments as results/W2_fine and results/W4_join except the seed.
set -e
cd "$(dirname "$0")/../.."
PY="python -I"; JOBS=4
replay() {
  local out=$1 u=$2; shift 2
  echo "[$(date +%H:%M:%S)] replay $out"
  for ((k = 0; k < JOBS; k++)); do
    $PY scripts/run_replay.py "data/$u" "$@" --shard "$k/$JOBS" --out "$out.s$k" > "$out.s$k.log" 2>&1 &
  done
  wait
  $PY scripts/merge_shards.py "$out" "$JOBS"
  for ((k = 0; k < JOBS; k++)); do rm -f "$out.s${k}_raw.csv" "$out.s${k}_summary.csv" "$out.s${k}_run.json"; done
  cat "$out".s*.log > "$out.log" && rm -f "$out".s*.log
}
M="B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8"
for s in 20261205 20261305; do
  replay results/seeds/W2_fine_seed$s W2 --ns 400,800,1600 --R 400 --seed $s --grid fine --K 8 --methods "$M"
done
replay results/seeds/W4_join_seed20261205 W4 --ns 1800,7200,14400 --R 400 --seed 20261205 --grid join --K 8,16
echo "[$(date +%H:%M:%S)] all done"

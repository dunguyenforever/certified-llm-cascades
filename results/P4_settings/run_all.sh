#!/usr/bin/env bash
# Setting-matched replays (P4): Stretto's targets and sample sizes, delta = 0.05. Run from plancert/.
set -e
PY=${PY:-python}
JOBS=4
M="B1 oracle;B2 fixed;B6 posterior;B7 grid LTT;PlanCert frontier K=8"
COMMON="--ns 50,100,150 --R 400 --seed 20261105 --K 8 --delta 0.05"
replay() {
  local out=$1 u=$2; shift 2
  echo "[$(date +%T)] replay $out"
  for ((k = 0; k < JOBS; k++)); do
    $PY scripts/run_replay.py "data/$u" "$@" --shard "$k/$JOBS" --out "$out.s$k" > "$out.s$k.log" 2>&1 &
  done
  wait
  $PY scripts/merge_shards.py "$out" "$JOBS"
  for ((k = 0; k < JOBS; k++)); do rm -f "$out.s${k}_raw.csv" "$out.s${k}_summary.csv" "$out.s${k}_run.json"; done
  cat "$out".s*.log > "$out.log" && rm -f "$out".s*.log
}
for t in 0.5 0.7 0.9; do
  tag=${t#0.}0
  replay results/P4_settings/W2_t${tag}_fine W2 $COMMON --grid fine --methods "$M" --recall $t --precision $t
  replay results/P4_settings/W4_t${tag}_join W4 $COMMON --grid join --methods "$M" --recall $t --precision $t
done
echo "[$(date +%T)] done"

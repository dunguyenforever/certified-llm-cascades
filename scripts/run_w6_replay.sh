#!/bin/bash
# W6 replay, as fixed in amendments/2026-11-29_W6.md: both arms (MiniLM -> Opus on `join`, MiniLM -> Haiku -> Opus on
# `join+three`) draw the same calibration samples (seed 20261105), then H13 is scored.
#   bash scripts/run_w6_replay.sh      # builds data/W6_2s and data/W6_3s from workloads/W6/all if missing; ~1 h on 5 cores
# The three-stage arm runs in JOBS shards (default 4), merged by merge_shards.py into the rows of one unsharded run.
set -e
cd "$(dirname "$0")/.."
PY="python -I"
JOBS=${JOBS:-4}
M="B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16;PlanCert fixed-seq IUT"
COMMON=(--ns 1800,7200,14400 --R 400 --K 8,16 --labels all --seed 20261105 --h8 --log-plans)
[ -f data/W6_2s/meta.json ] || $PY scripts/build_universe.py workloads/W6/all/spec_2s.json data/W6_2s
[ -f data/W6_3s/meta.json ] || $PY scripts/build_universe.py workloads/W6/all/spec_3s.json data/W6_3s
mkdir -p results/W6
o2=results/W6/W6_2s_join
o3=results/W6/W6_3s_join_three
rm -f "$o3".s[0-9]*                     # shard files left by an earlier run must not be merged
$PY scripts/run_replay.py data/W6_2s --grid join "${COMMON[@]}" --methods "$M" --out "$o2" > "$o2.log" 2>&1 &
pid2=$!
pids=()
for ((k = 0; k < JOBS; k++)); do
  $PY scripts/run_replay.py data/W6_3s --grid join+three "${COMMON[@]}" --methods "$M" --shard "$k/$JOBS" \
    --out "$o3.s$k" > "$o3.s$k.log" 2>&1 &
  pids[k]=$!
done
failed=0                                # a bare `wait` returns 0 even when a replay failed
wait "$pid2" || { echo "two-stage replay failed, see $o2.log" >&2; failed=1; }
for ((k = 0; k < JOBS; k++)); do
  wait "${pids[k]}" || { echo "shard $k/$JOBS failed, see $o3.s$k.log" >&2; failed=1; }
done
[ "$failed" = 0 ] || exit 1
$PY scripts/merge_shards.py "$o3" "$JOBS"
for ((k = 0; k < JOBS; k++)); do rm -f "$o3.s${k}_raw.csv" "$o3.s${k}_summary.csv" "$o3.s${k}_run.json"; done
cat "$o3".s*.log > "$o3.log" && rm -f "$o3".s*.log
$PY scripts/score_w6.py

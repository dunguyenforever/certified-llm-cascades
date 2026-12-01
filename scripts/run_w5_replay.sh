#!/bin/bash
# W5 (filter then join) replay, as fixed in amendments/2026-11-27_W5.md, in JOBS shards (default 4), then merged.
#   bash scripts/run_w5_replay.sh          # builds data/W5 from workloads/W5/all if missing; ~2 h on 4 cores
# Same pattern as replay() in scripts/reproduce_all.sh; --log-plans only adds the delivered plan to the raw CSV.
set -e
cd "$(dirname "$0")/.."
PY="python -I"
JOBS=${JOBS:-4}
out=results/W5/W5_filter_join
M="B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16;PlanCert fixed-seq IUT"
[ -f data/W5/meta.json ] || $PY scripts/build_universe.py workloads/W5/all/spec.json data/W5
mkdir -p results/W5
rm -f "$out".s[0-9]*                    # shard files left by an earlier run must not be merged
pids=()
for ((k = 0; k < JOBS; k++)); do
  $PY scripts/run_replay.py data/W5 --grid three,join --ns 1800,7200,14400,28800 --R 400 --K 8,16 --labels rows \
    --seed 20261105 --methods "$M" --log-plans --shard "$k/$JOBS" --out "$out.s$k" > "$out.s$k.log" 2>&1 &
  pids[k]=$!
done
failed=0
for ((k = 0; k < JOBS; k++)); do        # a bare `wait` returns 0 even when a shard failed
  wait "${pids[k]}" || { echo "shard $k/$JOBS failed, see $out.s$k.log" >&2; failed=1; }
done
[ "$failed" = 0 ] || exit 1
$PY scripts/merge_shards.py "$out" "$JOBS"
for ((k = 0; k < JOBS; k++)); do rm -f "$out.s${k}_raw.csv" "$out.s${k}_summary.csv" "$out.s${k}_run.json"; done
cat "$out".s*.log > "$out.log" && rm -f "$out".s*.log
$PY scripts/score_w5.py > /dev/null
$PY scripts/make_w5_table.py

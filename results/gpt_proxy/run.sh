#!/bin/bash
# Phase 2 of amendments/2026-11-27_gpt_proxy.md: export, universe, fine-grid replay (4 shards), scores.
set -e
cd "$(dirname "$0")/../.."
PY="python -I"; JOBS=4
$PY scripts/run_w2_openai_proxy.py export ${DROP:+--drop-missing}
rm -rf data/W2_gptproxy
$PY scripts/build_universe.py workloads/W2/all_gptproxy/spec.json data/W2_gptproxy
out=results/gpt_proxy/W2_gptproxy_fine
M="B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16"
echo "[$(date +%H:%M:%S)] replay $out"
for ((k = 0; k < JOBS; k++)); do
  $PY scripts/run_replay.py data/W2_gptproxy --grid fine --ns 400,800,1600 --R 400 --seed 20261105 --K 8,16 \
    --methods "$M" --shard "$k/$JOBS" --out "$out.s$k" > "$out.s$k.log" 2>&1 &
done
wait
$PY scripts/merge_shards.py "$out" "$JOBS"
for ((k = 0; k < JOBS; k++)); do rm -f "$out.s${k}_raw.csv" "$out.s${k}_summary.csv" "$out.s${k}_run.json"; done
cat "$out".s*.log > "$out.log" && rm -f "$out".s*.log
$PY results/gpt_proxy/score.py
echo "[$(date +%H:%M:%S)] all done"

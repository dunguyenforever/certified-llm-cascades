#!/bin/bash
# H12 (amendments/2026-11-29_weak_proxy.md), after both passes: export, universes, pairing check, fine-grid replays
# (4 shards each, merged), scores.   bash results/nano_proxy/run.sh        (from plancert/, no API calls)
# ARMS="low" for one arm; DROP=1 to drop units without a score (amendment rule); JOBS=<shards>.
set -e
cd "$(dirname "$0")/../.."
PY="python -I"; JOBS=${JOBS:-4}
M="B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16"
suffix() { [ "$1" = minimal ] && echo min || echo "$1"; }
for arm in ${ARMS:-low minimal}; do
  s=$(suffix "$arm")
  if [ -f "data/W2_nano_${s}_run/openai_proxy_results.jsonl" ]; then      # without the raw results (a clean
    $PY scripts/run_w2_nano_proxy.py --effort "$arm" export ${DROP:+--drop-missing}   # clone) use workloads/ as is
  fi
  $PY scripts/build_universe.py "workloads/W2/all_nano_$s/spec.json" "data/W2_nano_$s"
done
$PY results/nano_proxy/check_pairing.py
for arm in ${ARMS:-low minimal}; do
  s=$(suffix "$arm")
  out="results/nano_proxy/W2_nano_${s}_fine"
  echo "[$(date +%H:%M:%S)] replay $out ($JOBS shards)"
  pids=()
  for ((k = 0; k < JOBS; k++)); do
    $PY scripts/run_replay.py "data/W2_nano_$s" --grid fine --ns 400,800,1600 --R 400 --seed 20261105 --K 8,16 \
      --methods "$M" --shard "$k/$JOBS" --out "$out.s$k" > "$out.s$k.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  $PY scripts/merge_shards.py "$out" "$JOBS"
  for ((k = 0; k < JOBS; k++)); do rm -f "$out.s${k}_raw.csv" "$out.s${k}_summary.csv" "$out.s${k}_run.json"; done
  cat "$out".s*.log > "$out.log" && rm -f "$out".s*.log
done
$PY results/nano_proxy/score.py
echo "[$(date +%H:%M:%S)] all done"

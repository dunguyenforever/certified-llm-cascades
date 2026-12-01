#!/bin/bash
# One command that rebuilds every result of the paper from this repository alone: no model calls, no API keys and
# no third-party text. The real workloads are rebuilt from their exports in workloads/ (IDs, labels and scores).
#
#   bash scripts/reproduce_all.sh            # everything (a few hours on a 12-core machine)
#   bash scripts/reproduce_all.sh tables     # only rebuild the tables and hypothesis scores from results/ (seconds)
#   bash scripts/reproduce_all.sh sims       # simulations and the f/eps pilot, then the tables, the g* check and the
#                                            # hindsight-gap split (scripts/hindsight_gap.py)
#   bash scripts/reproduce_all.sh real       # every real-workload replay, then the tables
#   bash scripts/reproduce_all.sh bargain    # BARGAIN's released library beside B4 (needs the library, see bargain())
#   JOBS=12 bash scripts/reproduce_all.sh    # shards per real-workload replay (default 6)
#
# Every replay uses the arguments recorded in its *_run.json. A replay split into shards gives exactly the rows of an
# unsharded run (plancert/replay.py), so the merged outputs equal the stored ones. Stored outputs in results/ are
# overwritten. Paper tables: see "Paper tables" in README.md.
set -e
cd "$(dirname "$0")/.."
PY="python -I"
JOBS=${JOBS:-6}
what=${1:-all}
log() { echo "[$(date +%H:%M:%S)] $*"; }

# ----------------------------------------------------------------------------------------------- universes
universes() {
  log "universes from workloads/"
  for pair in W2:W2/all W2_o2:W2/all_o2 W2_H:W2/all_H W2_S:W2/all_S W2_HS:W2/all_HS W2_gpt:W2/all_gpt \
              W2_gptref:W2/all_gptref W2_weak:W2/all_weak W2_weakest:W2/all_weakest W2_pilot:W2/pilot W4:W4/all \
              W5:W5/all W2_gptproxy:W2/all_gptproxy W2_nano_low:W2/all_nano_low W2_nano_min:W2/all_nano_min; do
    u=${pair%%:*}; src=${pair#*:}
    [ -f "data/$u/meta.json" ] || $PY scripts/build_universe.py "workloads/$src/spec.json" "data/$u"
  done
  # W6 has one export and two specs: MiniLM -> Opus (2s) and MiniLM -> Haiku -> Opus (3s)
  for a in 2s 3s; do
    [ -f "data/W6_$a/meta.json" ] || $PY scripts/build_universe.py "workloads/W6/all/spec_$a.json" "data/W6_$a"
  done
}

# ----------------------------------------------------------------------------------------------- replays
# replay OUT UNIVERSE [run_replay.py arguments...]: JOBS shards in parallel, then merged into OUT_{raw,summary}.csv.
# A failed shard stops the run before anything is merged.
replay() {
  local out=$1 u=$2; shift 2
  local k failed=0 pids=()
  log "replay $out"
  mkdir -p "$(dirname "$out")"
  rm -f "$out".s[0-9]*                    # shard files left by an earlier run must not be merged
  for ((k = 0; k < JOBS; k++)); do
    $PY scripts/run_replay.py "data/$u" "$@" --shard "$k/$JOBS" --out "$out.s$k" > "$out.s$k.log" 2>&1 &
    pids[k]=$!
  done
  for ((k = 0; k < JOBS; k++)); do        # a bare `wait` returns 0 even when a shard failed
    wait "${pids[k]}" || { echo "replay $out: shard $k/$JOBS failed, see $out.s$k.log" >&2; failed=1; }
  done
  [ "$failed" = 0 ] || exit 1
  $PY scripts/merge_shards.py "$out" "$JOBS"
  for ((k = 0; k < JOBS; k++)); do rm -f "$out.s${k}_raw.csv" "$out.s${k}_summary.csv" "$out.s${k}_run.json"; done
  cat "$out".s*.log > "$out.log" && rm -f "$out".s*.log
}

COMMON="--ns 400,800,1600 --R 400 --seed 20261105"
W2M="B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16;PlanCert frontier K=8 hoeffding;PlanCert frontier K=8 eb;PlanCert fixed-seq IUT;PlanCert fixed-seq delta/2"
K8M="B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8"
P2M="$K8M;PlanCert frontier K=16"
PILOTM="B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16;PlanCert fixed-seq IUT;PlanCert fixed-seq delta/2"
W5M="B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16;PlanCert fixed-seq IUT"
SEEDM="B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8"
P4M="B1 oracle;B2 fixed;B6 posterior;B7 grid LTT;PlanCert frontier K=8"

real() {
  universes
  # W2 main study (H1-H4, tab:w2) and its pilot
  replay results/W2_fine W2 $COMMON --grid fine --K 8,16 --methods "$W2M"
  replay results/W2_coarse W2 $COMMON --grid coarse --K 8,16 --methods "$W2M"
  replay results/pilot/W2pilot_fine W2_pilot --ns 400,800,1600 --R 100 --seed 20261105 --grid fine --K 8,16 --methods "$PILOTM"
  replay results/pilot/W2pilot_coarse W2_pilot --ns 400,800,1600 --R 100 --seed 20261105 --grid coarse --K 8,16 --methods "$PILOTM"
  # W4 join (H1, H2, H6, tab:w4), also scored against the gold labels
  replay results/W4_join W4 --ns 1800,7200,14400 --R 400 --seed 20261105 --grid join --K 8,16
  replay results/W4_join_gold W4 --ns 1800,7200,14400 --R 400 --seed 20261105 --grid join --K 8,16 --h8
  # H8 second Opus run, H7 three-stage cascade
  replay results/H7H8/W2_h8_fine W2_o2 $COMMON --grid fine --K 8 --methods "$K8M" --h8
  for u in H S HS; do
    replay results/H7H8/W2_${u}_three W2_$u $COMMON --grid three --K 8 --methods "$K8M"
  done
  # H9 second oracle family (tab:w2h9)
  replay results/H9/W2_gpt_fine W2_gpt $COMMON --grid fine --K 8 --methods "$K8M" --h8
  replay results/H9/W2_gptref_fine W2_gptref $COMMON --grid fine --K 8 --methods "$K8M"
  # exploratory: other targets and weaker proxies
  replay results/P2/W2_t80_fine W2 $COMMON --grid fine --K 8,16 --methods "$P2M" --recall 0.8 --precision 0.8
  replay results/P2/W2_t95_fine W2 $COMMON --grid fine --K 8,16 --methods "$P2M" --recall 0.95 --precision 0.95
  replay results/P2/W2_weak_fine W2_weak $COMMON --grid fine --K 8,16 --methods "$P2M"
  replay results/P2/W2_weakest_fine W2_weakest $COMMON --grid fine --K 8,16 --methods "$P2M"
  # W5: a filter on the left review, then the W4 join (H10, tab:w5); the filter is labeled once per distinct review
  replay results/W5/W5_filter_join W5 --ns 1800,7200,14400,28800 --R 400 --seed 20261105 --grid three,join --K 8,16 \
    --labels rows --log-plans --methods "$W5M"
  # H11: OpenAI gpt-6-luna as the W2 proxy, Opus as the oracle
  replay results/gpt_proxy/W2_gptproxy_fine W2_gptproxy $COMMON --grid fine --K 8,16 --methods "$P2M"
  # H12: OpenAI gpt-5-nano as the W2 proxy at low and at minimal reasoning effort
  for s in low min; do
    replay results/nano_proxy/W2_nano_${s}_fine W2_nano_$s $COMMON --grid fine --K 8,16 --methods "$P2M"
  done
  # H13: W6, the two arms on the same samples (tab:w6), also scored against the gold labels
  replay results/W6/W6_2s_join W6_2s --ns 1800,7200,14400 --R 400 --seed 20261105 --grid join --K 8,16 \
    --labels all --h8 --log-plans --methods "$W5M"
  replay results/W6/W6_3s_join_three W6_3s --ns 1800,7200,14400 --R 400 --seed 20261105 --grid join+three --K 8,16 \
    --labels all --h8 --log-plans --methods "$W5M"
  # exploratory: other seeds (Section 7, "Exploratory: other seeds")
  for s in 20261205 20261305; do
    replay results/seeds/W2_fine_seed$s W2 --ns 400,800,1600 --R 400 --seed $s --grid fine --K 8 --methods "$SEEDM"
  done
  replay results/seeds/W4_join_seed20261205 W4 --ns 1800,7200,14400 --R 400 --seed 20261205 --grid join --K 8,16
  # exploratory: Stretto's settings (delta = 0.05, targets 0.5 / 0.7 / 0.9, n = 50 / 100 / 150)
  for t in 0.5 0.7 0.9; do
    tag=${t#0.}0
    replay results/P4_settings/W2_t${tag}_fine W2 --ns 50,100,150 --R 400 --seed 20261105 --K 8 --delta 0.05 \
      --grid fine --recall $t --precision $t --methods "$P4M"
    replay results/P4_settings/W4_t${tag}_join W4 --ns 50,100,150 --R 400 --seed 20261105 --K 8 --delta 0.05 \
      --grid join --recall $t --precision $t --methods "$P4M"
  done
}

sims() {
  log "simulations (paper_sim_tables.sh all)"
  bash scripts/paper_sim_tables.sh all
  log "f/eps pilot"
  rm -f results/pilot_f_eps/*_summary.csv
  $PY scripts/pilot_f_eps.py > results/pilot_f_eps/run.log 2>&1
}

tables() {
  universes
  log "tables and hypothesis scores"
  $PY scripts/make_paper_tables.py               # tab:simA (cut and full), tab:simB, compare.md
  $PY scripts/make_simC_table.py > /dev/null     # proxy strength and targets (quoted in Section 8)
  $PY scripts/make_w2_table.py                   # tab:w2 and the W2 figure
  $PY scripts/make_w4_table.py > /dev/null       # tab:w4
  $PY scripts/score_w2.py > /dev/null            # results/W2_hypotheses.txt (H1-H4)
  $PY scripts/score_w4.py > /dev/null            # results/W4_hypotheses.txt (H1, H2, H6)
  $PY scripts/make_w2_h7h8.py > /dev/null        # results/H7H8/scores.txt (H7, H8)
  $PY scripts/make_w2_h9.py > /dev/null          # tab:w2h9, results/H9/scores.txt (H9)
  $PY scripts/make_w2_p2_table.py > /dev/null    # exploratory runs
  $PY scripts/score_w5.py > /dev/null            # results/W5/hypotheses.txt (H10)
  $PY results/gpt_proxy/score.py > /dev/null     # results/gpt_proxy/scores.txt and summary.md (H11)
  $PY scripts/make_w5_table.py > /dev/null       # tab:w5
  $PY results/nano_proxy/score.py > /dev/null    # results/nano_proxy/scores.txt (H12)
  $PY scripts/score_w6.py > /dev/null            # results/W6/H13_scores.txt and .json (H13)
  $PY scripts/make_w6_table.py > /dev/null       # tab:w6
  local lib=${BARGAIN_ROOT:-../external/BARGAIN-3502b1a}   # the BARGAIN summary loads the library, as bargain() does
  if [ -d "$lib" ]; then
    $PY scripts/summarize_bargain.py > /dev/null # results/bargain/summary_tables.md (from the stored BARGAIN runs)
  else
    log "BARGAIN library not found at $lib: its summary skipped (results/bargain/ keeps the stored one)"
  fi
  $PY scripts/make_p4_settings.py > /dev/null    # Stretto's settings: results/P4_settings/summary.md
  $PY results/seeds/summarize.py > /dev/null     # other seeds: results/seeds/summary.md
  $PY scripts/trace_example.py > /dev/null       # tab:example: results/example/
  log "tables written to results/tables/ (tab:example to results/example/)"
}

gstar() {   # g* check and the split of the gap to the hindsight optimum (Section 4.7); minutes, not seconds
  log "g* check and hindsight gap"
  $PY scripts/check_gstar.py > results/gstar_check.log 2>&1
  mkdir -p results/hindsight_gap
  $PY scripts/hindsight_gap.py > results/hindsight_gap/run.log 2>&1
}

bargain() {  # BARGAIN's released library beside B4 on W4 and each W2 filter (end of Section 7); no model calls.
  # The library is not part of this repository: clone github.com/ucbepic/BARGAIN at commit 3502b1a into
  # ../external/BARGAIN-3502b1a (next to this repository) or set BARGAIN_ROOT. Without it this step is skipped.
  local lib=${BARGAIN_ROOT:-../external/BARGAIN-3502b1a}
  if [ ! -d "$lib" ]; then log "BARGAIN library not found at $lib: skipped (results/bargain/ keeps the stored runs)"; return; fi
  universes
  log "BARGAIN library beside B4"
  $PY scripts/replay_b4_single_filter.py
  rm -f results/bargain/bargain_raw.csv          # run_bargain.py resumes from an existing file, so start afresh
  rm -f results/bargain/bargain_pr_regions.csv   # bargain_pr_regions.py resumes from it too
  $PY scripts/run_bargain.py --workers "$JOBS"
  $PY scripts/bargain_pr_regions.py --workers "$JOBS"
  $PY scripts/summarize_bargain.py
}

case "$what" in
  all) real; bargain; sims; tables; gstar ;;
  tables) tables ;;
  sims) sims; tables; gstar ;;
  real) real; tables ;;
  bargain) bargain ;;
  universes) universes ;;
  *) echo "usage: bash scripts/reproduce_all.sh [all|tables|sims|real|bargain|universes]" >&2; exit 2 ;;
esac
log "done"

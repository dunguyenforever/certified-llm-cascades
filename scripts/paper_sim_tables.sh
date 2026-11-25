#!/bin/bash
# Regenerates the simulated Tables 4-6 of the paper with the plancert package (estimated-cost selection).
# Usage: bash scripts/paper_sim_tables.sh [table4|table5|table6|tableC|all]
set -e
cd "$(dirname "$0")/.."
PY="python -I"
mkdir -p results data
which=${1:-all}
gen() { [ -f "data/$2/meta.json" ] || $PY scripts/make_synthetic.py "$1" "data/$2" --seed "$3"; }

A_METHODS="B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert path Bonferroni;PlanCert fixed-seq delta/2;PlanCert fixed-seq IUT;PlanCert fixed-seq 2-fold;PlanCert frontier K=8;PlanCert frontier K=16"

if [ "$which" = table4 ] || [ "$which" = all ]; then
  gen setupA_indep synthA_indep 20261105
  gen setupA_corr synthA_corr 20262105
  $PY scripts/run_replay.py data/synthA_indep --ns 400,800,1600 --R 400 --seed 20261105 --methods "$A_METHODS" --out results/table4_indep > results/table4_indep.log 2>&1 &
  $PY scripts/run_replay.py data/synthA_corr  --ns 400,800,1600 --R 400 --seed 20262105 --methods "$A_METHODS" --out results/table4_corr  > results/table4_corr.log 2>&1 &
fi
if [ "$which" = table5 ] || [ "$which" = all ]; then
  gen setupA_indep synthA_indep 20261105
  $PY scripts/run_replay.py data/synthA_indep --grid fine --ns 400,800,1600 --R 200 --seed 20261105 \
    --methods "B6 posterior;B7 grid LTT;PlanCert fixed-seq IUT;PlanCert frontier K=8" --out results/table5 > results/table5.log 2>&1 &
fi
if [ "$which" = table6 ] || [ "$which" = all ]; then
  gen setupB synthB 20266105
  B="PlanCert frontier K=8;PlanCert frontier K=8 hoeffding"
  for P in 0.9 -1; do
    tag=$([ "$P" = "-1" ] && echo none || echo p90)
    $PY scripts/run_replay.py data/synthB --grid join --ns 20000,80000,160000 --R 100 --seed 20266105 --labels all \
      --precision $P --methods "$B" --out results/table6_${tag}_uniform > results/table6_${tag}_uniform.log 2>&1 &
    $PY scripts/run_replay.py data/synthB --grid join --ns 20000,80000,160000 --R 100 --seed 20266105 --labels all \
      --precision $P --importance --methods "$B" --out results/table6_${tag}_importance > results/table6_${tag}_importance.log 2>&1 &
  done
fi
if [ "$which" = tableC ] || [ "$which" = all ]; then
  # proxy strength and targets (tab:simC); the reference row reuses table4_indep
  C_METHODS="B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8"
  [ -f data/synthA_indep_weak/meta.json ] || $PY scripts/make_synthetic.py setupA_indep data/synthA_indep_weak --seed 20261105 --a1 3,2 --a2 2.6,1.8
  [ -f data/synthA_indep_weakest/meta.json ] || $PY scripts/make_synthetic.py setupA_indep data/synthA_indep_weakest --seed 20261105 --a1 2.5,2 --a2 2.2,1.8
  gen setupA_indep synthA_indep 20261105
  $PY scripts/run_replay.py data/synthA_indep_weak    --ns 400,800,1600 --R 400 --seed 20261105 --methods "$C_METHODS" --out results/simC_weak    > results/simC_weak.log 2>&1 &
  $PY scripts/run_replay.py data/synthA_indep_weakest --ns 400,800,1600 --R 400 --seed 20261105 --methods "$C_METHODS" --out results/simC_weakest > results/simC_weakest.log 2>&1 &
  $PY scripts/run_replay.py data/synthA_indep --recall 0.8  --precision 0.8  --ns 400,800,1600 --R 400 --seed 20261105 --methods "$C_METHODS" --out results/simC_t80 > results/simC_t80.log 2>&1 &
  $PY scripts/run_replay.py data/synthA_indep --recall 0.95 --precision 0.95 --ns 400,800,1600 --R 400 --seed 20261105 --methods "$C_METHODS" --out results/simC_t95 > results/simC_t95.log 2>&1 &
fi
wait
echo done

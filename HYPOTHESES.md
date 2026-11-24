# Frozen hypotheses and analysis plan: real-model study (PVLDB 2027 submission)

**Frozen:** 2026-11-24. The git commit that adds this file is the timestamp. Any later change to this file
must be a new commit, and the paper must report what changed and why.

The settings below were chosen from the W2 pilot (300 units, described at the end) and from the simulations in §8.
No run on the full W2 universe existed when this file was committed: the full oracle and proxy passes had not been submitted.

## 1. Workloads
| ID | Data | Plan | N | Stages | Status |
|---|---|---|---|---|---|
| W2 | CGA-WIKI (ConvoKit), `workloads/W2/units.csv` | `personal_attack` AND `content_dispute` | 4,176 | 2 (proxy, oracle) | main study |
| W4 | one FDJ join, 300 × 300 subsampled pairs | join only | 90,000 | 2 (embedding, oracle) | only if its oracle pass finishes by Thu Nov 27; otherwise it is dropped and H6 is reported as not tested |

- Models: the proxy is `claude-haiku-5-5` (verbalized confidence, 0–100, divided by 100). The oracle is `claude-opus-5-5` (yes/no). Both run at effort low with structured JSON output. The prompts are in `workloads/W2/prompts.json`.
- Ground truth is one cached oracle run per (predicate, unit). Validity is measured against that realization (§7, "relative to the oracle").
- Costs: oracle call = 1. The proxy stage cost is the measured mean dollar cost per call relative to the oracle (pilot: 0.023), recomputed from the full-pass usage and written into `spec.json` by `run_w2_wiki.py export`.

## 2. Fixed settings (all methods, all cells)
- Targets: τ_R = τ_P = 0.9. δ = 0.1.
- Calibration budget: n ∈ {400, 800, 1600} labeled units (W2). Units are sampled uniformly with replacement from the cached universe (`plancert.replay`).
- Repetitions: R = 400 per cell. Common random numbers: within a repetition, all methods see the same sampled units. Seed 20261105.
- PlanCert: split fraction f = 0.3, margin ε = 0.02, frontier with K = 8 as the headline (K = 16 is reported as an ablation). Betting tests, intersection-union joint rule.
- Grids: **fine** is `StageGrid.uniform(0.7, 0.5, 0.05)` per stage: 170 pairs per predicate, 28,900 plans for W2. It is the headline grid. **coarse** is the §8 7 × 7 grid: 48 pairs per predicate, 2,304 plans. It is used only for the second clause of H4.
- Methods: B1 always oracle, B2 fixed thresholds, B4 BARGAIN-style even split, B6 posterior, B7 grid LTT, PlanCert frontier K = 8 and K = 16. Ablations: PlanCert fixed-sequence IUT vs δ/2, and Hoeffding and empirical Bernstein instead of betting. B3 and B5 are cut (see TODO.md).
- Labels: `label_mode="all"`, meaning a sampled unit is labeled by the oracle on every predicate and pays each call.
- **Primary cost metric:** total cost = execution cost on the full universe + calibration-label cost, divided by the cost of the oracle plan B1. "Saves X% over B4" means the mean over repetitions of the paired relative difference (B4 − method) / B4, at the same n. Its 95% CI comes from a paired bootstrap over repetitions (10,000 resamples).
- Violation: in a repetition, the delivered plan has population recall < 0.9 or population precision < 0.9 against the cached oracle. Report the rate with a Wilson 95% interval.

The replay is run with:
```
python scripts/run_replay.py data/W2 --grid fine   --ns 400,800,1600 --R 400 --K 8,16 --out results/W2_fine
python scripts/run_replay.py data/W2 --grid coarse --ns 400,800,1600 --R 400 --K 8,16 --out results/W2_coarse
```
The ablation methods are included in the same runs.

## 3. Hypotheses (decision rules fixed now)
- **H1 (validity).** In every (workload, grid, n) cell, the PlanCert violation rate is at most δ + 2·SE, where SE = sqrt(δ(1−δ)/R) = 0.015. So the bound is a rate ≤ 0.130 at R = 400. *Fails* if any cell exceeds it.
- **H2 (heuristic baselines can violate).** B6 violates at a rate above δ = 0.1 (point estimate) in at least one W2 or W4 cell. B3 is cut, so only B6 is tested. **Pilot expectation: H2 fails on W2.** B6 violated in at most 2% of pilot repetitions, because the proxy is strong and the targets are loose relative to it. We report it either way and do not add cells or targets to rescue it.
- **H3 (plan-level vs even split).** On W2 (fine grid), PlanCert frontier K = 8 saves **at least 10%** total cost over B4 at every n ∈ {400, 800, 1600}. *Fails* at any n where the paired-mean saving is below 10%. We also report whether the bootstrap CI excludes 0.
  - Pilot: 23.8%, 51.8% and 16.5% at n = 400 / 800 / 1600. The threshold is set well below the pilot minimum because the pilot universe has only 300 units.
- **H4 (frontier vs grid LTT).**
  - (a) On the fine grid (28,900 plans > 10⁴), with **n ≤ 400**, PlanCert K = 8 has lower mean total cost than B7.
  - (b) On the coarse grid at n = 1600, B7's mean total cost is at most PlanCert K = 8's + 0.01.
  - The pilot supports n = 400 only: at n = 800 on the fine grid the two differed by 0.004.
- **H6 (joins, W4 only).** At the largest n for which PlanCert certifies in at least half of the repetitions, the calibration labels make up **more than 25%** of PlanCert's total cost. Also, at every n with n > (1 − ρ̂)N, PlanCert's mean total cost is ≥ 1 (certification does not pay), where ρ̂ is the oracle fraction of the delivered plan. The 25% threshold comes from setup B (labels about 0.08 of a 0.25 total, i.e. 32%). The workload's base rate π is reported. If W4 is not run, H6 is reported as "not tested".

Not tested in this submission: H5 (IUT vs δ/2 is reported as a simulation ablation only), H7 (three-stage) and H8 (second oracle run).

## 4. What gets reported regardless of outcome
- Every cell of the table above, including failed hypotheses, the fallback rates and the hindsight optimum of the grid.
- B2 has no guarantee, but in the pilot it was cheap and valid (exec 0.37, no violations). It is reported in the main table as is.
- The break-even: with N = 4,176, calibration labels at n = 1600 are about 0.38 of the oracle plan cost by themselves. This is what limits savings on W2, and the paper says so.

## 5. Pilot that fixed these values
- Data: 300 units (`data/W2_run/pilot.csv`, seed 20261124). Both models were run on both predicates: 1,200 calls, 0 failures, $1.90. These 300 units are also part of the full universe, and the paper says so.
- Oracle base rates: personal_attack 0.59, content_dispute 0.68, both 0.43 (128 / 300). Proxy AUC vs oracle: 0.974 and 0.942.
- Replay on the pilot universe: R = 100, both grids, n ∈ {400, 800, 1600}. Units are sampled with replacement from the 300, and costs are rescaled to N = 4,176. Raw output is in `results/pilot/`.
  - Hindsight-best execution cost is 0.14. PlanCert K = 8 total cost (fine grid) is 0.85, 0.56 and 0.71 at the three n.
  - B4 is 1.12, 1.18 and 0.85. B7 is 1.12, 0.56 and 0.71.
  - No PlanCert cell violated more than 1%.
- f, ε and K were **not** tuned on the pilot. They keep the §8 values (f = 0.3, ε = 0.02, K = 8) so that the simulation and the real study use one configuration.

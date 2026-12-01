# W6: Rotten Tomatoes reviews join, with a Haiku pair proxy (H13)

The hypotheses, settings and commands were fixed in
`amendments/2026-11-29_W6.md` before the full pass. Sealed SHA-256 `d602e0cc…4d01` at 10:55:02; committed by the
user in `b707755` at 10:56:34 (a rewrite of `dd61bef` that only removed a local folder path from 13 files of
`pilot_sim/`) and checked by the runner at 10:56:58, before the first full-pass request. The hash still matches. Every number below comes from `H13_scores.txt` / `H13_scores.json` (written by `scripts/score_w6.py`)
and the replay outputs in this folder.

## Workload

- **Movies:** 4 movies from the same crawl as W4 (none of W4's 10): lakeview_terrace, frozen_ii,
  lara_croft_tomb_raider_the_cradle_of_life and suicide_squad_2016.
- **Reviews:** 75 per side per movie, so N = 300 × 300 = 90,000 pairs. 22,500 of them (0.25) are same-movie pairs.
- **Predicate:** W4's same_movie_same_verdict. The oracle is Opus 5.5.
- **Proxies:**
  - MiniLM (cost 0).
  - Haiku 5.5, which gives a confidence from 0 to 100. Its cost is c_H = 0.02631 of an Opus call, as measured on
    the full pass.
- **Opus labels:** |Y\*| = 12,514 (π = 0.1390), against gold π = 0.1481.
- **Opus vs gold** (on all 90,000 pairs, as in W4):
  - Agreement 0.9596, κ = 0.836; TP 11,103, FP 1,411, FN 2,228, TN 75,258.
  - No Opus yes on a different-movie pair.
- **AUC against Opus:**

  | Proxy | All pairs | Within a movie | Same vs different movie |
  |---|---|---|---|
  | Haiku | 0.978 | 0.828 | n/a |
  | MiniLM | 0.939 | 0.524 | 0.9999 |

## Spend

- **Total:** $106.07 on key label `account1`, under the $126 cap. This covers the smoke test, the 1,000-pair pilot
  and the full pass.
- **Calls:** 90,000 Opus and 90,000 Haiku calls, by Batch. All results were collected, with 0 failed attempts.
- **Per call:** Opus $0.001148 (482 in / 18 out tokens); Haiku $0.000030 (500 in / 21 out).
- **Against the estimate:** above the amendment's ~$99 estimate, because Opus inputs averaged slightly more tokens
  than planned.

## H13 verdicts (R = 400, δ = 0.1, τ = 0.9, K = 8, labels "all", seed 20261105)

| Part | Claim | Result | Verdict |
|---|---|---|---|
| (a) | Violation rate ≤ 0.130 in every PlanCert cell of both arms | Worst cell in 2s: 0.000 [0.000, 0.009]. Worst cell in 3s: 0.010 [0.004, 0.025] (fixed-seq IUT, n = 1,800). The worst PlanCert K = 8 cell is 0.0025. | **PASS** |
| (b) | 3s arm, K = 8, every n: certified in ≥ 85% of runs, with the bootstrap upper end of the mean total cost < 0.40 | n = 1,800: 370/400 = 0.925, cost 0.261 [0.240, 0.283]. n = 7,200: 400/400, cost 0.241 [0.240, 0.241]. n = 14,400: 400/400, cost 0.320 [0.320, 0.321]. | **PASS** |
| (c) | 2s arm, K = 8, n = 1,800: more certified runs than W4 | W6: 392/400 = 0.980 [0.961, 0.990]. W4: 135/400 = 0.338 [0.293, 0.385]. | **PASS** |

The 3s arm runs MiniLM → Haiku → Opus on `join+three` (2,448 plans; hindsight-best execution cost 0.109). The 2s arm
runs MiniLM → Opus on `join` (153 plans; hindsight-best 0.207). Both arms draw the same calibration samples.

## Reported regardless (no verdict)

### Same-movie reference plan

The plan runs Opus on every same-movie pair and rejects every other pair. It needs no labels and gives no
certificate.

- **Cost:** 0.250 of B1.
- **Against Opus:** recall 1.000, precision 1.000.
- **Against gold:** recall 0.833, precision 0.887.

PlanCert K = 8 costs less than this plan in one cell only: the 3s arm at n = 7,200 (0.241). In every other cell it
costs more:

| Arm | n = 1,800 | n = 7,200 | n = 14,400 |
|---|---|---|---|
| 2s | 0.275 | 0.304 | 0.382 |
| 3s | 0.261 | (0.241, the one cell below) | 0.320 |

At 14,400 the labels alone cost 0.16. The low total cost against B1 therefore comes mostly from the movie
structure, which MiniLM finds almost perfectly. Certifying a plan inside the same-movie block adds little at these
label costs.

### Haiku's effect (paired 3s − 2s, K = 8)

| n | 3s − 2s total cost |
|---|---|
| 1,800 | −0.015 [−0.033, +0.004] |
| 7,200 | −0.063 [−0.064, −0.062] |
| 14,400 | −0.062 [−0.062, −0.062] |

Execution cost falls from 0.224 (2s) to 0.161 (3s) at n = 7,200.

### Against the baselines (saving (B − P)/B, K = 8)

**n = 1,800.** PlanCert costs more than both baselines in both arms:
- 2s: −0.042 against B4 and −0.051 against B7.
- 3s: −0.052 against B4 and −0.205 [−0.303, −0.113] against B7. B7 grid LTT costs 0.216, with no violations and no
  fallback.

**n ≥ 7,200.** The methods are within 0.01 of each other.

**B6 posterior** has no guarantee. In the 3s arm it violates in 8.5%, 9.0% and 7.3% of runs.

### Label share of PlanCert K = 8's total cost

| Arm | n = 1,800 | n = 7,200 | n = 14,400 |
|---|---|---|---|
| 2s | 7% | 26% | 42% |
| 3s | 8% | 33% | 50% |

### Planning simulation against the result

The simulation was fitted to the pilot (semi-synthetic; `pilot_sim/SUMMARY.md`). It predicted these K = 8 costs:

| Arm | n = 1,800 | n = 7,200 | n = 14,400 | Certified at n = 1,800 |
|---|---|---|---|---|
| 3s | 0.266 | 0.256 | 0.332 | 0.933 |
| 2s | 0.286 | 0.308 | 0.384 | 0.967 |

Observed: 3s 0.261, 0.241 and 0.320 (certified 0.925 at 1,800); 2s 0.275, 0.304 and 0.382 (certified 0.980). The
prediction is close throughout.

## Reading

W6 is a workload where PlanCert certifies almost always and costs a quarter to a third of B1, as H13 required.
Adding Haiku as a middle stage lowers cost by about 6 points of B1 at n ≥ 7,200.

The saving over B1 comes almost entirely from the block structure, though. A free, uncertified "same movie only"
plan already costs 0.25. Against the baselines PlanCert is level from n = 7,200 and more expensive at n = 1,800.
So W6 supports "certification is cheap and reliable here", not "certification beats simple plans here".

## Files

- `H13_scores.txt`, `H13_scores.json`: the scores, the regardless block and every cell.
- `W6_2s_join_{raw,summary}.csv`, `_run.json`, `.log`: the 2s replay.
- `W6_3s_join_three_{raw,summary}.csv`, `_run.json`, `.log`: the 3s replay. It ran as 4 shards, merged by
  `merge_shards.py`; each has 9,600 rows = 8 methods × 3 n × 400 runs.
- `replay_driver.log`: the replay driver's output.
- `pilot_sim/`: the planning simulation from before the full pass. It is semi-synthetic and not a result.
- Inputs: `workloads/W6/all/` (IDs, labels and scores only), built into `data/W6_2s` and `data/W6_3s`.
- Rerun: `bash scripts/run_w6_replay.sh`, about 1 h on 5 cores.

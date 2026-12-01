# Worked example: one PlanCert run on W2

Written by `scripts/trace_example.py` from `results/W2_fine_run.json`, `results/W2_fine_raw.csv` and the universe cache `data/W2`. No number is typed by hand.

## The run

- Method `PlanCert frontier K=8`, fine grid (28,900 plans: 170 threshold pairs per predicate), N = 4,176, |Y*| = 1,795, B1 (always oracle) costs 6529 oracle calls.
- n = 800, f = 0.3, K = 8, eps = 0.02, targets 0.9 / 0.9, delta = 0.1; each candidate is tested at alpha = delta/K = 0.0125, so a test rejects when its wealth reaches K/delta = 80.
- Repetition 349 of 400 at n = 800 (seed 20261105). It was picked as the certified repetition whose total cost is closest to the median over the 381 certified repetitions, 0.5113 of B1 (with 381 runs the median is a run, so the distance is 0).
- The sample was redrawn as `run_replay` draws it (one `default_rng(20261105)` stream, all 400 samples of n = 400 first). Rerunning `plancert()` on it reproduces the stored row: recall 0.9754874651810584, precision 0.9652701212789415, execution cost 1738.5525500000003, label cost 1600.0, total 0.5113420967988973 of B1. The script also checks that its step-by-step recomputation gives the same candidates, certification outcomes and plan as `plancert()`.

## Step 1: label and split

800 units drawn uniformly with replacement (727 distinct), each labeled by the oracle on both predicates. The first 240 (f = 0.3) form A, the remaining 560 form B. A holds 89 units in Y* and B holds 251.

## Step 2: propose on A

Plug-in recall, precision and cost of all 28,900 plans on A. 5,535 plans clear both targets by eps = 0.02. Scanning them by estimated cost and keeping a plan whenever its slack beats every cheaper kept plan gives a frontier of 10 plans, thinned to K = 8 (evenly spaced along the frontier). Candidates are listed from conservative to aggressive.

Thresholds are (a, b) per predicate: Haiku's score s rejects the unit if s < a, accepts it if s >= b, and sends it to the oracle otherwise; (0, 1.01) is the oracle. Costs are execution only, in oracle calls and as a fraction of B1.

| # | personal_attack | content_dispute | Rec on A | Prec on A | slack | est. cost | est. / B1 |
|---|---|---|---|---|---|---|---|
| 1 | (0.15, 0.85) | (0.15, 0.9) | 1.0000 | 1.0000 | 1.0000 | 3434.5 | 0.5260 |
| 2 | (0.15, 0.85) | (0.15, 0.75) | 1.0000 | 0.9889 | 0.8889 | 2599.3 | 0.3981 |
| 3 | (0.15, 0.55) | (0.15, 0.75) | 1.0000 | 0.9780 | 0.7802 | 2061.1 | 0.3157 |
| 4 | (0.2, 0.55) | (0.15, 0.75) | 0.9888 | 0.9778 | 0.7778 | 1834.5 | 0.2810 |
| 5 | (0.25, 0.55) | (0.15, 0.75) | 0.9663 | 0.9773 | 0.6629 | 1659.7 | 0.2542 |
| 6 | (0.2, 0.55) | (0.15, 0.65) | 0.9888 | 0.9565 | 0.5652 | 1643.1 | 0.2517 |
| 7 | (0.25, 0.5) | (0.15, 0.65) | 0.9663 | 0.9348 | 0.3478 | 1434.3 | 0.2197 |
| 8 | (0.25, 0.5) | (0.2, 0.65) | 0.9326 | 0.9326 | 0.3258 | 1364.7 | 0.2090 |

## Step 3: certify on B

For each candidate, the recall and precision betting tests run over the 560 units of B in order. W is the wealth; a test rejects (certifies its target) once W reaches 80. Final W is after the last unit; max W is the running maximum, which decides; t is the first unit at which W reached the threshold. The candidate is certified when both tests reject (intersection-union, no split of delta).

| # | mean z_R | W_R final | W_R max | t_R | mean z_P | W_P final | W_P max | t_P | certified |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0413 | 1.76e+05 | 1.76e+05 | 216 | 0.0445 | 7.03e+05 | 7.03e+05 | 195 | yes |
| 2 | 0.0413 | 1.76e+05 | 1.76e+05 | 216 | 0.0396 | 8.78e+04 | 8.78e+04 | 216 | yes |
| 3 | 0.0413 | 1.76e+05 | 1.76e+05 | 216 | 0.0332 | 4.24e+03 | 4.24e+03 | 253 | yes |
| 4 | 0.0395 | 8.32e+04 | 8.32e+04 | 255 | 0.0330 | 4.02e+03 | 4.02e+03 | 255 | yes |
| 5 | 0.0377 | 3.48e+04 | 3.48e+04 | 282 | 0.0329 | 3.81e+03 | 3.81e+03 | 256 | yes |
| 6 | 0.0395 | 8.32e+04 | 8.32e+04 | 255 | 0.0186 | 9.83 | 12.5 | - | no |
| 7 | 0.0377 | 3.48e+04 | 3.48e+04 | 282 | 0.0168 | 6 | 7.55 | - | no |
| 8 | 0.0377 | 3.48e+04 | 3.48e+04 | 282 | 0.0168 | 6 | 7.55 | - | no |

## Step 4: select

Among the certified candidates, the cheapest by cost estimated on the whole sample of n units (any rule is valid here, since the candidate list depends on A alone):

- candidate 1: estimated 3563.9 oracle calls
- candidate 2: estimated 2723.5 oracle calls
- candidate 3: estimated 1994.3 oracle calls
- candidate 4: estimated 1821.8 oracle calls
- candidate 5: estimated 1716.9 oracle calls

Delivered: candidate 5.

## What the certificate did not see: population values

Recall, precision and execution cost of each candidate on the whole universe (from the cached oracle pass; unknown to PlanCert).

| # | recall | precision | meets both | exec. cost | exec. / B1 | certified |
|---|---|---|---|---|---|---|
| 1 | 0.9900 | 0.9978 | yes | 3584.6 | 0.5490 | yes |
| 2 | 0.9900 | 0.9900 | yes | 2790.6 | 0.4274 | yes |
| 3 | 0.9900 | 0.9658 | yes | 2039.3 | 0.3123 | yes |
| 4 | 0.9844 | 0.9656 | yes | 1861.0 | 0.2850 | yes |
| 5 | 0.9755 | 0.9653 | yes | 1738.6 | 0.2663 | yes |
| 6 | 0.9844 | 0.9536 | yes | 1668.0 | 0.2555 | no |
| 7 | 0.9755 | 0.9516 | yes | 1539.6 | 0.2358 | no |
| 8 | 0.9627 | 0.9510 | yes | 1439.6 | 0.2205 | no |

## The delivered plan

- Thresholds: personal_attack (0.25, 0.55), content_dispute (0.15, 0.75).
- Population recall 0.9755 and precision 0.9653 (44 of 1,795 positives lost, 63 false positives; per predicate lost [32, 12], false accepts [48, 16]).
- personal_attack: 4,176 units reach it; Haiku accepts 2,057, rejects 1,425 and sends 694 to the oracle; cost 791.5.
- content_dispute: 2,399 units reach it; Haiku accepts 1,283, rejects 225 and sends 891 to the oracle; cost 947.0.
- Execution 1738.6 oracle-call equivalents = 0.2663 of B1 (oracle calls alone 0.2428 of B1).
- Labels: 800 units x 2 oracle calls = 1600 = 0.2451 of B1.
- Total 3338.6 = 0.5113 of B1.

## Margin

Eq. (gstar) with n_B = 560, pi = 0.4298, K = 8: g* = 0.0572. The delivered plan's recall margin is 0.0755 and its precision margin 0.0653. For precision, Eq. (gstar) with the density of Yhat, 0.4344, in place of pi gives g* = 0.0569. Margin / g*: recall 1.32, precision 1.15.

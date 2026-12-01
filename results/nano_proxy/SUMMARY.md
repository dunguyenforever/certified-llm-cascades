# W2 with `gpt-5-nano` as the proxy, two arms (H12)

Amendment `amendments/2026-11-29_weak_proxy.md`; oracle Claude Opus run 1 (unchanged); W2, 4,176 units, both predicates; fine grid, n = 400 / 800 / 1600, R = 400, seed 20261105. Scores: `scores.txt` (`python -I results/nano_proxy/score.py`).

## In short

- **low** (mean AUC 0.741 against Haiku's 0.951, weaker): H12 (a) holds, (b) holds, (c) holds. PlanCert K = 8 costs 1.081 / 1.154 / 1.319 of B1 at n = 400 / 800 / 1600; its interval lies below B1 at no n.
- **minimal** (mean AUC 0.838 against Haiku's 0.951, weaker): H12 (a) holds, (b) fails, (c) holds. PlanCert K = 8 costs 0.987 / 0.906 / 1.063 of B1 at n = 400 / 800 / 1600; its interval lies below B1 at n = 800 only.

## Verdicts

"holds" and "fails" refer to the hypothesis part.

| arm | AUC personal_attack / content_dispute | mean (weaker if <= 0.9013) | weaker? | (a) PlanCert K=8 violates at most 0.130 (rates at n=400/800/1600) | (b) B2 violates (its recall / precision) | (c) PlanCert K=8 costs more than with Haiku (difference at n=400/800/1600 [95% CI]) | H12 |
|---|---|---|---|---|---|---|---|
| low | 0.7415 / 0.7412 (Haiku 0.9737 / 0.9289) | 0.7413 | yes | 0.003 / 0.000 / 0.000: holds | 0.937 / 0.741: holds | +0.240 [+0.208, +0.273] / +0.593 [+0.574, +0.610] / +0.604 [+0.596, +0.612]: holds | (a) holds, (b) holds, (c) holds |
| minimal | 0.9025 / 0.7742 (Haiku 0.9737 / 0.9289) | 0.8383 | yes | 0.003 / 0.000 / 0.000: holds | 0.989 / 0.996: fails | +0.146 [+0.113, +0.179] / +0.345 [+0.325, +0.363] / +0.348 [+0.340, +0.356]: holds | (a) holds, (b) fails, (c) holds |

## PlanCert K = 8 against B1 (total cost as a share of B1)

| arm | n = 400 | n = 800 | n = 1600 |
|---|---|---|---|
| low | 1.081 [1.076, 1.087], fallback 0.23 | 1.154 [1.146, 1.161], fallback 0.03 | 1.319 [1.312, 1.326], fallback 0.00 |
| minimal | 0.987 [0.973, 1.001], fallback 0.45 | 0.906 [0.895, 0.916], fallback 0.02 | 1.063 [1.056, 1.070], fallback 0.00 |
| Haiku | 0.841, fallback 0.57 | 0.561, fallback 0.05 | 0.715, fallback 0.00 |
| gpt-6-luna (H11) | 0.891, fallback 0.49 | 0.672, fallback 0.03 | 0.789, fallback 0.00 |

## Arm low: violation, cost and fallback

| method | n | violation [Wilson] | cost / B1 | fallback | Haiku: violation / cost / fallback | cost minus Haiku [95% CI] |
|---|---|---|---|---|---|---|
| B1 oracle | 400 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 400 | 1.000 [0.990, 1.000] | 0.265 | 0.00 | 0.000 / 0.350 / 0.00 | -0.084 [-0.084, -0.084] |
| B4 even split | 400 | 0.000 [0.000, 0.010] | 1.123 | 1.00 | 0.000 / 1.123 / 1.00 | +0.000 [+0.000, +0.000] |
| B6 posterior | 400 | 0.100 [0.074, 0.133] | 0.874 | 0.00 | 0.068 / 0.294 / 0.00 | +0.581 [+0.574, +0.587] |
| B7 grid LTT | 400 | 0.000 [0.000, 0.010] | 1.123 | 1.00 | 0.000 / 1.123 / 1.00 | +0.000 [+0.000, +0.000] |
| PlanCert frontier K=8 | 400 | 0.003 [0.000, 0.014] | 1.081 | 0.23 | 0.000 / 0.841 / 0.57 | +0.240 [+0.208, +0.273] |
| PlanCert frontier K=16 | 400 | 0.003 [0.000, 0.014] | 1.081 | 0.23 | 0.000 / 0.846 / 0.58 | +0.235 [+0.202, +0.268] |
| B1 oracle | 800 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 800 | 1.000 [0.990, 1.000] | 0.265 | 0.00 | 0.000 / 0.350 / 0.00 | -0.084 [-0.084, -0.084] |
| B4 even split | 800 | 0.000 [0.000, 0.010] | 1.244 | 0.86 | 0.000 / 1.195 / 0.82 | +0.048 [+0.038, +0.059] |
| B6 posterior | 800 | 0.115 [0.087, 0.150] | 0.982 | 0.00 | 0.115 / 0.400 / 0.00 | +0.581 [+0.577, +0.586] |
| B7 grid LTT | 800 | 0.000 [0.000, 0.010] | 1.199 | 0.00 | 0.000 / 0.547 / 0.00 | +0.652 [+0.647, +0.657] |
| PlanCert frontier K=8 | 800 | 0.000 [0.000, 0.010] | 1.154 | 0.03 | 0.000 / 0.561 / 0.05 | +0.593 [+0.574, +0.610] |
| PlanCert frontier K=16 | 800 | 0.000 [0.000, 0.010] | 1.151 | 0.02 | 0.000 / 0.567 / 0.06 | +0.584 [+0.564, +0.603] |
| B1 oracle | 1600 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 1600 | 1.000 [0.990, 1.000] | 0.265 | 0.00 | 0.000 / 0.350 / 0.00 | -0.084 [-0.084, -0.084] |
| B4 even split | 1600 | 0.000 [0.000, 0.010] | 1.457 | 0.00 | 0.000 / 0.885 / 0.00 | +0.572 [+0.568, +0.575] |
| B6 posterior | 1600 | 0.115 [0.087, 0.150] | 1.221 | 0.00 | 0.105 / 0.640 / 0.00 | +0.581 [+0.578, +0.585] |
| B7 grid LTT | 1600 | 0.000 [0.000, 0.010] | 1.325 | 0.00 | 0.000 / 0.709 / 0.00 | +0.616 [+0.611, +0.620] |
| PlanCert frontier K=8 | 1600 | 0.000 [0.000, 0.010] | 1.319 | 0.00 | 0.000 / 0.715 / 0.00 | +0.604 [+0.596, +0.612] |
| PlanCert frontier K=16 | 1600 | 0.000 [0.000, 0.010] | 1.314 | 0.00 | 0.000 / 0.712 / 0.00 | +0.602 [+0.595, +0.610] |

PlanCert K = 8 misses: 1 of 400 at n = 400 (short by at most 0.0089); 0 of 400 at n = 800; 0 of 400 at n = 1600.

PlanCert K = 8 minus each baseline, same repetitions: n=400 B2 fixed +0.816 [+0.811, +0.822]; n=400 B4 even split -0.041 [-0.047, -0.035]; n=400 B6 posterior +0.207 [+0.200, +0.215]; n=400 B7 grid LTT -0.041 [-0.047, -0.035]; n=800 B2 fixed +0.888 [+0.881, +0.896]; n=800 B4 even split -0.090 [-0.098, -0.083]; n=800 B6 posterior +0.172 [+0.163, +0.180]; n=800 B7 grid LTT -0.045 [-0.053, -0.038]; n=1600 B2 fixed +1.054 [+1.047, +1.061]; n=1600 B4 even split -0.138 [-0.144, -0.131]; n=1600 B6 posterior +0.098 [+0.091, +0.105]; n=1600 B7 grid LTT -0.006 [-0.012, +0.001].

## Arm minimal: violation, cost and fallback

| method | n | violation [Wilson] | cost / B1 | fallback | Haiku: violation / cost / fallback | cost minus Haiku [95% CI] |
|---|---|---|---|---|---|---|
| B1 oracle | 400 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 400 | 0.000 [0.000, 0.010] | 0.852 | 0.00 | 0.000 / 0.350 / 0.00 | +0.502 [+0.502, +0.502] |
| B4 even split | 400 | 0.000 [0.000, 0.010] | 1.123 | 1.00 | 0.000 / 1.123 / 1.00 | +0.000 [+0.000, +0.000] |
| B6 posterior | 400 | 0.107 [0.081, 0.142] | 0.619 | 0.00 | 0.068 / 0.294 / 0.00 | +0.325 [+0.321, +0.330] |
| B7 grid LTT | 400 | 0.000 [0.000, 0.010] | 1.123 | 1.00 | 0.000 / 1.123 / 1.00 | +0.000 [+0.000, +0.000] |
| PlanCert frontier K=8 | 400 | 0.003 [0.000, 0.014] | 0.987 | 0.45 | 0.000 / 0.841 / 0.57 | +0.146 [+0.113, +0.179] |
| PlanCert frontier K=16 | 400 | 0.003 [0.000, 0.014] | 0.988 | 0.46 | 0.000 / 0.846 / 0.58 | +0.142 [+0.109, +0.175] |
| B1 oracle | 800 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 800 | 0.000 [0.000, 0.010] | 0.852 | 0.00 | 0.000 / 0.350 / 0.00 | +0.502 [+0.502, +0.502] |
| B4 even split | 800 | 0.000 [0.000, 0.010] | 1.235 | 0.82 | 0.000 / 1.195 / 0.82 | +0.039 [+0.031, +0.048] |
| B6 posterior | 800 | 0.075 [0.053, 0.105] | 0.722 | 0.00 | 0.115 / 0.400 / 0.00 | +0.322 [+0.319, +0.324] |
| B7 grid LTT | 800 | 0.000 [0.000, 0.010] | 0.972 | 0.00 | 0.000 / 0.547 / 0.00 | +0.425 [+0.419, +0.431] |
| PlanCert frontier K=8 | 800 | 0.000 [0.000, 0.010] | 0.906 | 0.02 | 0.000 / 0.561 / 0.05 | +0.345 [+0.325, +0.363] |
| PlanCert frontier K=16 | 800 | 0.000 [0.000, 0.010] | 0.904 | 0.03 | 0.000 / 0.567 / 0.06 | +0.337 [+0.316, +0.357] |
| B1 oracle | 1600 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 1600 | 0.000 [0.000, 0.010] | 0.852 | 0.00 | 0.000 / 0.350 / 0.00 | +0.502 [+0.502, +0.502] |
| B4 even split | 1600 | 0.000 [0.000, 0.010] | 1.293 | 0.00 | 0.000 / 0.885 / 0.00 | +0.408 [+0.405, +0.411] |
| B6 posterior | 1600 | 0.055 [0.037, 0.082] | 0.957 | 0.00 | 0.105 / 0.640 / 0.00 | +0.318 [+0.316, +0.319] |
| B7 grid LTT | 1600 | 0.000 [0.000, 0.010] | 1.077 | 0.00 | 0.000 / 0.709 / 0.00 | +0.368 [+0.364, +0.373] |
| PlanCert frontier K=8 | 1600 | 0.000 [0.000, 0.010] | 1.063 | 0.00 | 0.000 / 0.715 / 0.00 | +0.348 [+0.340, +0.356] |
| PlanCert frontier K=16 | 1600 | 0.000 [0.000, 0.010] | 1.058 | 0.00 | 0.000 / 0.712 / 0.00 | +0.346 [+0.339, +0.353] |

PlanCert K = 8 misses: 1 of 400 at n = 400 (short by at most 0.0153); 0 of 400 at n = 800; 0 of 400 at n = 1600.

PlanCert K = 8 minus each baseline, same repetitions: n=400 B2 fixed +0.136 [+0.122, +0.149]; n=400 B4 even split -0.135 [-0.149, -0.121]; n=400 B6 posterior +0.368 [+0.355, +0.382]; n=400 B7 grid LTT -0.135 [-0.149, -0.121]; n=800 B2 fixed +0.054 [+0.043, +0.065]; n=800 B4 even split -0.329 [-0.340, -0.318]; n=800 B6 posterior +0.183 [+0.173, +0.194]; n=800 B7 grid LTT -0.066 [-0.076, -0.055]; n=1600 B2 fixed +0.211 [+0.204, +0.218]; n=1600 B4 even split -0.230 [-0.237, -0.224]; n=1600 B6 posterior +0.105 [+0.099, +0.112]; n=1600 B7 grid LTT -0.015 [-0.021, -0.008].

## Proxy diagnostics

| arm | predicate | who | share >= 0.95 | share >= 0.8 (Opus yes among them) | share < 0.2 (Opus yes among them) | share in between | distinct values |
|---|---|---|---|---|---|---|---|
| low | personal_attack | arm | 0.005 | 0.500 (0.751) | 0.266 (0.119) | 0.234 | 31 |
| low | personal_attack | Haiku | 0.078 | 0.366 (0.988) | 0.313 (0.014) | 0.321 | 49 |
| low | content_dispute | arm | 0.000 | 0.699 (0.815) | 0.069 (0.055) | 0.232 | 33 |
| low | content_dispute | Haiku | 0.046 | 0.497 (0.969) | 0.187 (0.118) | 0.315 | 43 |
| minimal | personal_attack | arm | 0.000 | 0.040 (0.970) | 0.174 (0.034) | 0.785 | 62 |
| minimal | personal_attack | Haiku | 0.078 | 0.366 (0.988) | 0.313 (0.014) | 0.321 | 49 |
| minimal | content_dispute | arm | 0.000 | 0.036 (0.926) | 0.005 (0.000) | 0.960 | 56 |
| minimal | content_dispute | Haiku | 0.046 | 0.497 (0.969) | 0.187 (0.118) | 0.315 | 43 |

Exploratory (not part of H12), where the arm and Haiku disagree sharply:
- low: personal_attack: scores >= 0.8 on 383 of 1295 units with Opus no and Haiku <= 0.2, and <= 0.2 on 25 of 1509 with Opus yes and Haiku >= 0.8; content_dispute: scores >= 0.8 on 176 of 701 units with Opus no and Haiku <= 0.2, and <= 0.2 on 7 of 2013 with Opus yes and Haiku >= 0.8.
- minimal: personal_attack: scores >= 0.8 on 1 of 1295 units with Opus no and Haiku <= 0.2, and <= 0.2 on 12 of 1509 with Opus yes and Haiku >= 0.8; content_dispute: scores >= 0.8 on 6 of 701 units with Opus no and Haiku <= 0.2, and <= 0.2 on 0 of 2013 with Opus yes and Haiku >= 0.8.

| arm | mean tokens in / out (reasoning) | $ per call (Batch) | stage cost (Haiku 0.0234) | hindsight-best execution / B1 (Haiku 0.136) | model reported |
|---|---|---|---|---|---|
| low | 733 / 144.5 (124.9) | $0.0000468 | 0.0157 | 0.712 | gpt-5-nano-2025-08-07 |
| minimal | 733 / 20.0 (0.0) | $0.0000207 | 0.0069 | 0.446 | gpt-5-nano-2025-08-07 |

## Context (exploratory, not part of H12)

- gpt-6-luna (H11): mean AUC 0.9519; PlanCert K=8 violations 0.000 / 0.000 / 0.003.
- PlanCert K=8 cost, minimal minus low: n=400 -0.094 [-0.109, -0.080]; n=800 -0.248 [-0.261, -0.235]; n=1600 -0.256 [-0.266, -0.247].

## Spend and run record

- Study spend, both arms, smoke test included: **$0.5639** (budget guard's conservative figure $0.6358); cap $5.
- low: 0 smoke calls; 8352 of 8,352 requests scored; 0 failed attempts; 0 direct retries; $0.3912; model gpt-5-nano-2025-08-07. Batches: batch_6b0c46160c408190b96fe0afa8857d67 (8352 requests, created 2026-11-29T10:34:46, completed).
- minimal: 5 smoke calls; 8352 of 8,352 requests scored; 0 failed attempts; 0 direct retries; $0.1727; model gpt-5-nano-2025-08-07. Batches: batch_6b0c461f3d1881908a7064eca4616c13 (8352 requests, created 2026-11-29T10:34:55, completed).
- Amendment commit recorded before the first call: sha256 2986cc934eeeb5c46b9d0cabfcf83ee3b545c620d297205f2904249b74c06273; commit 7420ed0e8e4b262656c307c19f4777cd4004fb8c 2026-11-29T10:33:51-05:00; checked before the first call 2026-11-29T10:34:19-0500.

## Run facts and deviations (the amendment asks for these here)

- **Record.** The author committed the amendment alone as `7420ed0` on 2026-11-29 at 10:33:51 (UTC-5), SHA-256
  `2986cc934eeeb5c46b9d0cabfcf83ee3b545c620d297205f2904249b74c06273` (equal to the hash recorded under `data/` before
  the commit). The first API call of the study was the first smoke call at 10:34:22.
- **Smoke test (minimal arm).** 5 direct calls, 10:34:22 to 10:34:26, Chat Completions, all 5 parsed, snapshot
  `gpt-5-nano-2025-08-07`; mean 719 input and 20 output tokens per call, 0 reasoning tokens; $0.0002 at standard
  prices. The answers were not printed or read. The low arm had no new smoke test (amendment); its budget estimate
  came from H11's 10 smoke calls of 2026-11-27.
- **Passes.** One Batch of 8,352 requests per arm, submitted 10:34:46 (low) and 10:34:55 (minimal), completed 10:44:20
  and 10:50:14. Every request returned a score: 0 failed attempts, 0 direct retries, 0 units dropped.
- **Spend.** Estimated in the amendment: about $0.45 (low) and $0.20 (minimal). Billed from reported usage: see the run
  record above; the minimal arm's figure includes its smoke test.
- **Deviations from the amendment:** none.
- **Shared code.** `scripts/run_replay.py` was changed at 10:31 on 2026-11-29 by the W6 work (per-stage grids written
  with `+`). With `--grid fine` it builds the same grids as before; the pairing check at 10:51 ran with the changed
  code and reproduced the frozen Haiku rows exactly, and no file of the `plancert` package or `run_replay.py` changed
  during the replays (hashes in `pairing_check.txt`, re-checked after them).
- **Checks on the outputs.** All 16,704 batch requests hold the text and question of the unit and predicate their
  `custom_id` decodes to, with the arm's reasoning effort; every exported score equals the collected answer. PlanCert's
  violations, mean costs, differences from Haiku with their intervals, and B2's recall and precision were recomputed
  from the raw CSVs and workload files by a separate script and agree with `scores.txt`.
- **Why low ranks below minimal (a reading, not tested).** The low arm often scores high where Opus says no and Haiku
  is confident of it (counts under Proxy diagnostics), the minimal arm almost never does. This looks like the model
  reporting its confidence in its own verdict instead of the probability of yes. The model's reasoning is not visible,
  and no run tests this.

## Files

- `amendments/2026-11-29_weak_proxy.md` (committed, `7420ed0`)
- `scripts/run_w2_nano_proxy.py` (new; `scripts/run_w2_openai_proxy.py` unchanged)
- `workloads/W2/all_nano_low/`, `workloads/W2/all_nano_min/` (IDs, Opus labels, nano scores and spec; no text)
- `results/nano_proxy/`: `run.sh`, `check_pairing.py`, `pairing_check.txt`, `score.py`, `W2_nano_{low,min}_fine_{raw,summary}.csv`,
  `_run.json` and `.log`, `run.log`, `run_record.json` (calls, dollars, batch times; read by `score.py` where `data/`
  is absent), `scores.txt`, `SUMMARY.md`, `notes.md`
- To reproduce without API calls: `bash results/nano_proxy/run.sh` (builds the universes from `workloads/`, needs
  `data/W2` and `data/W2_gptproxy` built as for tab:w2 and H11).
- git-ignored: `data/W2_nano_{low,min}_run/` (requests, results, batches, amendment hash), `data/W2_nano_{low,min}/`
  (universes)

# BARGAIN's released library beside B4

Run on Nov 29, 2026. No API calls were made: every label and score is cached.

**Library**
- github.com/ucbepic/BARGAIN (MIT), pinned at commit `3502b1a4ffa33ae5e5e99edecada8a127f222a58`.
  - The commit is dated June 10, 2026, 18:15 PDT (June 11 UTC) and is titled "Add BARGAIN_PR for combined precision + recall guarantees (#1)".
- Downloaded on Nov 29, 2026 into `external/BARGAIN-3502b1a/` in the project root.
- The SHA-256 of each library file used is in `bargain_run.json`.

**Protocol:** fixed before any run, in `PROTOCOL.md`.

**Setup:**
- Every cell has 400 runs, with δ = 0.1 and a target of 0.9 for recall and for precision.
- Cost is a fraction of B1, the oracle on every record. It counts every oracle call, plus the proxy on every record (0.023354 per record on W2, 0 on W4).
- BARGAIN used seeds 0–399, and B4 comes from the replay (seed 20261105), so every comparison is unpaired.
- `summary_tables.md` has the full tables: p10s, Wilson intervals, label ranges and cost breakdowns. `summary.csv` holds the same numbers.

## Main differences from B4, in numbers

### Finding 1. BARGAIN_PR, the joint mode, held its guarantee and cost less than B4 in every cell

| | W4 join (N = 90,000) | W2 personal_attack alone (N = 4,176) | W2 content_dispute alone (N = 4,176) |
|---|---|---|---|
| PR violation rate [Wilson 95%] | 0.018 [0.009, 0.036] | 0.007 [0.003, 0.022] | 0.025 [0.014, 0.045] |
| PR recall / precision, mean | 0.975 / 1.000 | 0.969 / 0.978 | 0.962 / 0.969 |
| PR cost / B1 | 0.121 | 0.258 | 0.355 |
| PR labels, mean (of which outside its oracle band) | 10,903 (621) | 978 (223) | 1,387 (273) |
| B4's n | 1,800 / 7,200 / 14,400 | 400 / 800 / 1,600 | 400 / 800 / 1,600 |
| B4 violation rate | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| B4 recall / precision, mean | 1.000 / 1.000, 0.975 / 0.975, 0.973 / 0.970 | 0.983 / 0.983, 0.964 / 0.965, 0.952 / 0.963 | 0.975 / 0.975, 0.963 / 0.958, 0.950 / 0.946 |
| B4 cost / B1 | 1.020 / 0.179 / 0.258 | 0.360 / 0.343 / 0.506 | 0.451 / 0.443 / 0.572 |
| PR − B4 at the smallest n [bootstrap 95%] | −0.899 [−0.902, −0.896] | −0.102 [−0.110, −0.094] | −0.096 [−0.105, −0.086] |
| PR − B4 at the middle n | −0.058 [−0.061, −0.055] | −0.085 [−0.092, −0.079] | −0.088 [−0.096, −0.080] |
| PR − B4 at the largest n | −0.137 [−0.140, −0.134] | −0.249 [−0.254, −0.243] | −0.217 [−0.224, −0.209] |

- **PR's violations:** all are recall misses (7, 3 and 10 runs), with the lowest recalls at 0.830, 0.856 and 0.807. Its precision never fell below 0.964.
- **B4:** it met the joint target in every run.
- **PlanCert's frontier (K = 8):** it costs about the same as B4 here, since with one operator there is little to choose. So PR − PlanCert is close to PR − B4. The exception is W4 at n = 1,800, where PlanCert costs 0.726 and PR − PlanCert is −0.604 [−0.645, −0.563].

### Finding 2. Where the gap comes from: almost all of PR's labels are its own execution
- **PR pays for its certificate only outside its oracle band.**
  - While searching for `t_P`, the sliding window labels every record of `[t_R, t_P)` on its way up. Those are exactly the records PR then sends to the oracle, so each is paid for once.
  - Its final pass found nothing left to label in any run.
  - Only the calls outside that band are extra: 0.007 of N on W4, 0.053 on personal_attack and 0.065 on content_dispute.
- **B4 pays for n uniform labels on top of its plan:** 0.020 / 0.080 / 0.160 of N on W4 and 0.096 / 0.192 / 0.383 on W2.
- **From the middle n on, PR's plan is the costlier one:** its oracle band is wider than B4's plan. At the smallest n, B4 falls back (W4) or picks a wider band (W2).
  - W4: PR sends 0.114 of N to the oracle, against 0.099 for B4 at n = 7,200 and 0.098 at n = 14,400.
  - W2: PR's bands are 0.181 (personal_attack) and 0.267 (content_dispute), against B4's 0.241 / 0.128 / 0.100 and 0.332 / 0.228 / 0.166.
- **The split of the gap** (share of N; execution includes the proxy):

| Cell | Execution: PR − B4 | Labels: PR − B4 | Total |
|---|---|---|---|
| W4, n = 1,800 (B4 falls back) | −0.886 | −0.013 | −0.899 |
| W4, n = 7,200 | +0.015 | −0.073 | −0.058 |
| W4, n = 14,400 | +0.016 | −0.153 | −0.137 |
| personal_attack, n = 400 | −0.060 | −0.042 | −0.102 |
| personal_attack, n = 800 | +0.053 | −0.138 | −0.085 |
| personal_attack, n = 1,600 | +0.081 | −0.330 | −0.249 |
| content_dispute, n = 400 | −0.065 | −0.030 | −0.096 |
| content_dispute, n = 800 | +0.038 | −0.126 | −0.088 |
| content_dispute, n = 1,600 | +0.101 | −0.318 | −0.217 |

- **What the split shows:**
  - From the middle n on, B4 certifies a cheaper plan than PR but spends more on labels than the plan saves.
  - At W2's smallest n (400 labels, tests at δ/340), B4 both picks a costlier plan and spends more on labels.
- **Label reuse explains only part of the gap.**
  - If B4 reused its labels, a sampled record inside its oracle band would not be paid for twice. The expected saving is at most n/N times the band:
    - W4: 0.008 and 0.016 at n = 7,200 and 14,400.
    - personal_attack: 0.023 / 0.025 / 0.038.
    - content_dispute: 0.032 / 0.044 / 0.063.
  - That is 11–50% of the measured gaps, leaving W4 at n = 1,800 aside.
  - The rest is the uniform sample itself. Most of B4's labels land outside its band, where they serve only the certificate: 0.072 and 0.144 of N on W4, against PR's 0.007.

### Finding 3. W4 at n = 1,800: B4 falls back to B1 in all 400 runs, while PR's precision is exact
- **Why B4 falls back:**
  - B4 runs its false-accept test at δ/306 for every plan, including plans that accept nothing on the proxy's word.
  - With the bet capped at 0.5, each sampled positive raises the wealth by at most a factor of 1.05. The test therefore needs about 165 sampled positives (log 3,060 / log 1.05).
  - A uniform sample of 1,800 holds about 100 positives, since 5.6% of W4's records are positive.
- **Why PR's precision is exact:**
  - The proxy cannot certify any top band on W4: the top 4,500 pairs by score have precision 0.556. So PR's accept region was empty in all 400 runs.
  - Every record PR returns is therefore oracle-confirmed, and its precision is exactly 1, with no estimate behind it.
- **PlanCert K = 8** falls back in 66% of runs at this n, at a cost of 0.726.
- **A possible change to B4 and PlanCert (noted, not made):** a plan that accepts nothing on the proxy has precision 1 by construction, so it could skip the false-accept test.

### Finding 4. The single-metric modes hold their own guarantees, but meet the joint target only by chance
- **Their own violation rates are all below δ:**
  - BARGAIN_R: 0.068 / 0.048 / 0.010 on W4, 0.052 / 0.010 / 0.000 on personal_attack and 0.048 / 0.005 / 0.000 on content_dispute.
  - BARGAIN_P: 0 on W4, 0.013 at every n on personal_attack and 0.058 / 0.060 / 0.050 on content_dispute.
  - BARGAIN_A: 0.000 on W4, 0.045 on personal_attack and 0.068 on content_dispute.
- **Share of runs meeting the joint 0.9/0.9 target:**

| Mode | W4 | W2 personal_attack | W2 content_dispute |
|---|---|---|---|
| BARGAIN_A (no budget) | 0.000 | 0.892 | 0.932 |
| BARGAIN_R, smallest / middle / largest n | 0 / 0 / 0 | 0.777 / 0.985 / 1.000 | 0.015 / 0.077 / 0.085 |
| BARGAIN_P, smallest / middle / largest n | 0 / 0 / 1.000 | 0.398 / 0.620 / 0.963 | 0.003 / 0.015 / 0.055 |

- **These joint successes are by-products, not guarantees.**
  - On W4, P accepts nothing, because even the top N/M = 4,500 records fail its precision test. It spends its budget labeling the top of the ranking and returns the positives it found.
    - At budget 14,400, that top 16% holds 99.9% of the positives. P then meets the joint target in all 400 runs at a cost of 0.160, below B4's 0.258 at the same n.
    - At 7,200 the same behavior gives recall 0.798.
  - On W4, A's accuracy target says little, since even an empty output has accuracy 0.944. A's precision is 0.605.
  - BARGAIN_R's precision is 0.55–0.56 on W4.
    - On personal_attack, the proxy's precision at R's recall threshold happens to be above 0.9 (0.912–0.924), so R meets the joint target there.
    - On content_dispute it is below (0.870–0.887).
- **Costs:**
  - R and P cost their budget plus the proxy: 0.020 / 0.080 / 0.160 on W4 and 0.119 / 0.215 / 0.406 on W2.
  - A costs 0.171, 0.219 and 0.356, using about 54 labels.

## 1. What the library does (source read on Nov 29)

### `BARGAIN_PR` is a joint recall and precision mode, so it is the main comparison
- **Signature:** `BARGAIN_PR(proxy, oracle, delta=0.1, target=0.9, W=50, M=20, sample_step=10, verbose=True, seed=0)`. `process(records)` returns the indexes it estimates positive.
- **Guarantee (docstring):** "precision >= target AND recall >= target with probability >= 1 - delta".
  - One `target` serves both metrics, so it fits τ_R = τ_P = 0.9 but not unequal targets.
- **δ split (union bound):**
  - Recall gets δ/2.
  - Precision gets δ/2.
    - If the sliding window proposes a threshold, its validation runs at δ/4, and a failed validation falls back to a search at δ/4.
    - If the window proposes nothing, the search runs at δ/2.
  - Within each phase, thresholds are tested in a fixed order and testing stops at the first failure, so there is no Bonferroni over thresholds.
- **It is a three-way cascade, not a set selection.** Records are ranked by `x = a·c + (1-a)(1-c)`, which is P(yes) (here `x = s`).
  - Below `t_R`: rejected, except records labeled positive while sampling.
  - `[t_R, t_P)`: sent to the oracle.
  - `[t_P, N)`: accepted on the proxy's word.
  - Every label is reused in the output: oracle-region records are never called twice, and labeled positives anywhere are returned.
  - Records labeled negative inside the accept region are still returned.
- **Phases:**
  1. **Recall threshold `t_R`.** It samples uniformly without replacement in batches of 50.
     - After each batch with at least 10 sampled positives, it tests the sampled positives' positions in increasing order: "share of positives at or above t ≥ target", a betting test at δ/2.
     - It stops at the first batch where some t passes, or once it has 100 positives (then `t_R = 0`).
  2. **Precision threshold `t_P`.**
     - A window of W = 50 slides up from `t_R`, labeling one new record per step, until the window's empirical precision reaches the target.
     - If no window does, it has labeled everything above `t_R`.
     - A proposed `t_P` is then validated on a uniform sample of `[t_P, N)` (a without-replacement anytime betting test, batches of 10). Otherwise, or if validation fails, it falls back to a BARGAIN_P-style search over `[t_R, N)` with M = 20 thresholds.
  3. **Final pass.** It labels whatever in `[t_R, t_P)` is still unlabeled.
- **Budget:** none. The number of labels is decided by the data.
- **Seed:** the constructor calls `np.random.seed(seed)`, numpy's global generator, and every permutation draws from it. Repetitions are reproducible: a re-run of all PR seeds matched exactly (Section 3).
- **What we noticed in the code:** these are observations, not proven failures. The measured violation rates are in the tables.
  - (a) Phase 1 re-tests after every batch with the default `fixed_sample_size=True` bet size, which is the fixed-n form, not the anytime form, and the candidate thresholds are data-dependent (the sampled positives' positions).
  - (b) Phase 2's validation sample can reuse the window labels that chose `t_P`.
  - The README documents P, R and A but not PR, which only the commit adds, with five example scripts.

### The three single-metric modes, checked against the plan's description
The plan's description holds. Nuances found in the code:
- **`BARGAIN_P(proxy, oracle, delta=0.1, target=0.9, budget=400, M=20, eta=0, seed=0)`:** a set selection.
  - It ranks by x, highest first. It tests the top N/M, 2N/M, … records in turn: precision ≥ target, a without-replacement anytime betting test at δ/(eta+1) = δ, stopping at the first failure. It returns the largest region that passed plus every sampled positive.
  - Leftover budget labels the records just below that region, and their positives are added.
  - It never calls the oracle on the remaining records.
  - Nuances:
    - The returned region drops its last tested record (off by one).
    - Its known negatives are still returned.
    - The leftover labels are added to its tally twice, but only after the labeling loop, so the double count does not cut the labeling short.
      - P used exactly `budget` labels in every run except 5. In those, the labeling reached the bottom of the ranking before the budget ran out (Section 3).
    - When even the top N/M records fail the test, nothing is accepted. P then spends the budget labeling the top of the ranking and returns the positives it found.
- **`BARGAIN_R(proxy, oracle, delta=0.1, target=0.9, budget=400, beta=0, r=150, seed=0)`:** with the default `beta = 0`, a set selection.
  - It draws `budget` records uniformly with replacement and sends all of them to the oracle, repeats included, so it makes exactly `budget` calls.
  - It keeps the largest sampled-positive position t whose "share of positives ≥ t ≥ target" passes a fixed-n betting test at δ, testing in increasing order and stopping at the first failure.
  - It returns every record at or above t plus the sampled positives.
  - The `beta > 0` branch carries its own docstring warning ("changes the statistical guarantees") and was not used.
- **`BARGAIN_A(proxy, oracle, target=0.9, delta=0.1, M=20, verbose=True, seed=0)`:** a cascade with an accuracy guarantee and no budget. Note that `target` comes before `delta` in its signature.
  - It ranks by the proxy's confidence in its own answer (not by P(yes)).
  - For each top region of size k·N/M, it tests the proxy's accuracy there against the adjusted target `(target·N − n_oracle)/n_proxy`, because the oracle part is exact.
    - It skips regions where that target is ≤ 0, without testing them.
    - It runs an anytime without-replacement betting test at δ, stopping at the first failure.
    - A heuristic stops a region after 50 samples if mean − sd < target.
  - Records in the passed region take the proxy's answer, except those sampled, and the rest go to the oracle.
- **Seeds:** as the plan says, `seed` sets numpy's global generator in each constructor. No mode can share B4's samples.

## 2. Adapter
- **Code:**
  - `scripts/bargain_adapter.py`
  - `scripts/run_bargain.py` (driver, 5 processes, resumable)
  - `scripts/bargain_pr_regions.py` (where PR's calls fall, plus a determinism check)
  - `scripts/replay_b4_single_filter.py` (B4 on each W2 filter alone)
  - `scripts/summarize_bargain.py` (tables)
- **Loading:** the library is loaded by path through a stub parent package. Its `__init__.py` and `GPTModels.py` (the only `openai` import) never run, and nothing is written into the downloaded folder.
- **No model calls:** API keys are removed from the environment, `openai` and `anthropic` imports are blocked, and socket connections raise.
- **`CachedProxy(Proxy)`:** `proxy_func(unit_id) = (s >= 0.5, s or 1 - s)`, matching the library's binary OpenAI proxy (answer, probability of that answer).
- **`CachedOracle(Oracle)`:** `oracle_func(unit_id, proxy_output) = (proxy_output == y, y)`.
- **Inputs:** `workloads/W2/all/{personal_attack,content_dispute}.csv` (`proxy_haiku`) and `workloads/W4/all/same_movie_same_verdict.csv` (`proxy_emb`). They hold the same labels and scores as the replay universes `data/W2` and `data/W4` (checked, Section 3).
- **Yes/no rule** (fixed before any run, `PROTOCOL.md`): yes iff s ≥ 0.5, on both workloads.
  - P, R and PR rank by x = s whatever the cut-off, so only BARGAIN_A depends on it.

## 3. Checks
- **Data.** The adapter's inputs hold the same labels as the replay universes. Their scores differ only through float32 storage, by at most 3e-8.
  - W4: N = 90,000, with 5,028 positives (0.056).
  - personal_attack: N = 4,176, with 2,353 positives (0.563).
  - content_dispute: N = 4,176, with 2,880 positives (0.690).
- **Determinism and where PR's calls fall.** `scripts/bargain_pr_regions.py` re-ran BARGAIN_PR for every workload and seed, and wrote `bargain_pr_regions.csv`.
  - All 1,200 re-runs (400 per workload) matched the main run's recall, precision, oracle calls, `t_R` and `t_P` exactly.
  - Every record of `[t_R, t_P)` was labeled in every run.
  - **Where the calls outside the band fall** (means per run):
    - W4: 621 below `t_R`, from phase 1's recall sample. There were none in the accept region, which was always empty.
    - personal_attack: 35 below `t_R` and 188 in the accept region.
    - content_dispute: 17 below `t_R` and 257 in the accept region.
  - **Known negatives in the output:** PR returns records it has already labeled negative inside its accept region, 8.3 per run on personal_attack and 12.7 on content_dispute (none on W4).
    - Dropping them would raise its precision a little at no cost, and recall would not change.
- **BARGAIN_P's label counts.** P used its whole budget in every run except 5, all on W2 at budget 1,600:
  - seed 177 on personal_attack (1,443 labels)
  - seeds 42, 50, 291 and 314 on content_dispute (970–1,486 labels)
  - What happened in those runs:
    - P accepted a large top region, then labeled every record below it before the budget ran out.
    - Their recall is 1.0, except 0.9997 in one run, where the off-by-one dropped a positive.
    - Their precision is 0.80–0.87, so all 5 count among P's own violations.
- **No model calls.** No API key was in any process environment, `openai` and `anthropic` could not be imported, and every socket connection raised. The library's GPT models were never loaded.

## 4. How this differs from B4's protocol
- **Labels.**
  - PR and A have no budget: the data decide how many labels they take, and PR reuses all of them in its output.
  - B4 draws n labels uniformly with replacement. Under PlanCert's accounting, it pays for them on top of the plan's execution.
  - R and P take budget = n, but they sample differently.
    - R samples with replacement and sends repeats to the oracle.
    - P samples without replacement inside the regions it tests, then labels down the ranking.
- **PR's split between labels and execution.**
  - `PROTOCOL.md` counted PR's calls made before `t_P` is set as labels, and its phase-3 calls as execution.
  - Phase 3 never made a call, so under that rule every PR call is a label: the `labels` column for PR is all its oracle calls.
  - This summary therefore also splits PR's calls by region (inside `[t_R, t_P)` or outside). That split was chosen after the runs, and it changes no measured number.
- **Precision when nothing is accepted.** PR's precision is exact when its accept region is empty. B4 tests every plan's false accepts (Finding 3).
- **Thresholds.** PR's thresholds are positions in the sorted order, so any of N. B4 picks from a fixed grid: 153 pairs on W4's join and 170 on W2's fine grid.
- **Multiplicity.**
  - B4 splits δ over 2m·|grid| Bonferroni tests: δ/306 on W4 and δ/340 on each W2 filter.
  - PR gives δ/2 to recall and δ/2 to precision (δ/4 + δ/4 when the window's candidate is validated). Within each phase it tests thresholds in a fixed sequence.
- **Scope.**
  - PR takes one target for both metrics and handles one operator.
  - W4's join is one scored predicate over the 90,000 candidate pairs, as in the paper's replay.
  - The paper's W2 is a conjunction of two filters. BARGAIN has no conjunction mode, so BARGAIN and B4 both ran on each filter alone, and these W2 numbers are not the paper's W2 numbers.
- **Seeds.** BARGAIN uses numpy's global generator with seeds 0–399, and B4's replay uses common random numbers from seed 20261105. The samples are not shared, so cost differences use an unpaired bootstrap.
- **Proxy.** Every method scores every record. A score costs 0.023354 on W2 (the paper's W2 stage cost) and 0 on W4.
- **Yes/no cut-off.** Only BARGAIN_A depends on it (s ≥ 0.5, fixed before any run).

## 5. Files
- **In `results/bargain/`:**
  - `PROTOCOL.md`: the protocol, written before any run.
  - `bargain_raw.csv`: one row per run, 9,600 in all. That is 3 workloads × (PR, A, R at 3 budgets, P at 3 budgets) × 400 seeds.
  - `bargain_run.json`: the pin, commit date, download date, SHA-256 of the library files used, settings, and Python and numpy versions.
  - `bargain_run.log`: the driver's log.
  - `bargain_pr_regions.csv`: PR re-runs, with where the calls fall and the determinism check. Logs are in `bargain_pr_regions_*.log`.
  - `b4_W2_{personal_attack,content_dispute}_{raw,summary}.csv` and `_run.json`: B1, B4 and PlanCert K=8 on each W2 filter alone, with the log in `b4_W2_replay.log`.
  - `summary.csv` and `summary_tables.md`: the generated tables.
- **Scripts in `scripts/`:** `bargain_adapter.py`, `run_bargain.py`, `bargain_pr_regions.py`, `replay_b4_single_filter.py` and `summarize_bargain.py`.
- **Library:** `external/BARGAIN-3502b1a/` in the project root, unmodified. Nothing was written into it.
- **To reproduce** (from `plancert/`, with the API keys unset):
  ```
  python scripts/replay_b4_single_filter.py
  python scripts/run_bargain.py --workers 5
  python scripts/bargain_pr_regions.py --workers 5
  python scripts/summarize_bargain.py
  ```

## 6. Not done, and limits
- **The paper's W2 conjunction** was not compared, because BARGAIN has one operator (Section 4). B4's W4 numbers are the paper's replay as it stands.
- **Non-default settings:** only the library's defaults were run. That leaves out `BARGAIN_R` with `beta > 0` (its docstring warns that this changes the guarantee), `BARGAIN_P` with `eta > 0`, and PR's `W`, `M` and `sample_step`.
- **Untested observations:** observations (a) and (b) on PR's code (Section 1) were not tested beyond the measured violation rates. Those rates are well below δ on these three workloads.
- **Not touched:** no shared code was changed, and no paper text was written.

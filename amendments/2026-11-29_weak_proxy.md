# Amendment, 2026-11-29: a weaker small-model proxy on W2, two arms (H12) (before any call of this study)

Written on 2026-11-29 before any API call of this study, smoke test included. It is committed to the repository before
the first call: the commit is its timestamp, and the runner refuses to call the API unless this file is committed and
unchanged. Its SHA-256 is recorded in `data/W2_nano_low_run/amendment.sha256` and
`data/W2_nano_min_run/amendment.sha256`, and the file is not changed after the commit; later events (smoke tokens,
spend, deviations) are written in `results/nano_proxy/SUMMARY.md`. Nothing in `HYPOTHESES.md` changes. This answers the
review item "Only Haiku and gpt-6-luna are proxies on W2, both strong; add a weaker small-model proxy with a recorded
hypothesis" (TODO H1). The H11 amendment named `gpt-5-nano` as the fallback for `gpt-6-luna`.

- **Proxy.** OpenAI `gpt-5-nano`, the nano model of an older generation than `gpt-6-luna`'s and cheaper than it,
  scores all 8,352 (predicate, conversation) pairs of W2 (4,176 units, both predicates), once per arm, through the
  Batch API (24 h window). H11's smoke test saw it as the snapshot `gpt-5-nano-2025-08-07`. Same system prompt,
  question, proxy instruction (confidence 0-100 that the answer is yes), strict JSON schema
  `{"confidence_yes": integer}` and cap of 2,000 output tokens as the Haiku proxy and H11. The score is
  `min(100, max(0, confidence_yes)) / 100`.
- **Two arms, each judged on its own** (the same requests, differing only in the reasoning effort):
  - **low:** reasoning effort `low`, the H11 runner's setting (as the Haiku proxy);
  - **minimal:** reasoning effort `minimal`.
- **Runner.** `scripts/run_w2_nano_proxy.py --effort low|minimal`. It builds each request and reads each answer with
  the H11 runner's functions (`scripts/run_w2_openai_proxy.py`, left unchanged, so H11 still reproduces) and changes
  only the model and the effort. Requests and results stay in `data/W2_nano_low_run/` and `data/W2_nano_min_run/`
  (git-ignored).
- **Oracle.** Unchanged: Claude Opus run 1 (`workloads/W2/all`, column `oracle`). No new oracle calls.
- **Model rule.** The API may report a dated snapshot behind the alias (`gpt-5-nano-YYYY-MM-DD`); an answer under any
  other model name counts as missing.
- **Smoke test (minimal arm only, before any batch).** 5 direct calls at standard prices: the first 5 pilot units, the
  two predicates taken in turn. It checks that the API accepts minimal effort and measures tokens and dollars. The
  answers are recorded with batch id `smoke`, but they are not printed, not read and never used. If the API rejects
  minimal effort on both endpoints (Chat Completions and Responses), or any of the 5 calls returns no parseable answer,
  the minimal arm is not run: H12 is reported as not tested for it, and no other effort or model replaces it. An error
  of the account or the service (no credit, outage) stops the run and is not a failure of the arm. The low arm has no
  new smoke test; its cost per call before the first batch comes from H11's 10 smoke calls of `gpt-5-nano` at low
  effort (2026-11-27, answers not read).
- **Prices** (developers.openai.com/api/docs/pricing, read 2026-11-27; $ per 1M tokens, input / cached input /
  output): `gpt-5-nano` 0.05 / 0.005 / 0.40; the Batch API is half.
- **Cost and budget.** Estimated: low about $0.45, minimal about $0.20, about $0.65 for both arms, approved on
  2026-11-29 with a cap of $5 for the whole study. Before each batch the runner projects the study's total (spent in
  both arms, plus the conservative cost per call times the requests in flight and still missing; uncached input charged
  at 1.25x as a cache write) and sends nothing above $5. If the cap stops an arm, H12 is reported as not tested for it,
  with the spend and the reason.
- **Failures.** As H11: a request that errors, hits the token cap, refuses or does not parse is resent by batch up to
  two more times, then as a direct call with up to 16,000 output tokens. A unit still lacking a score on either
  predicate leaves that arm's universe (`export --drop-missing`), and the count is reported.
- **Universes.** `workloads/W2/all_nano_low` and `workloads/W2/all_nano_min` (IDs, Opus labels and the new scores
  only), built into `data/W2_nano_low` and `data/W2_nano_min` with `scripts/build_universe.py`. Columns `oracle` and
  `proxy_nano`. **Proxy stage cost** = the arm's measured mean $ per call (as billed: Batch prices, reported usage)
  divided by Opus's $0.00299 per call; `oracle_cost` = 1.
- **Replay** (as H11: fine grid, n = 400 / 800 / 1600, R = 400, seed 20261105, other settings as §2), per arm:
  ```
  python scripts/run_replay.py data/W2_nano_low --grid fine --ns 400,800,1600 --R 400 --seed 20261105 --K 8,16 \
    --methods "B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16" \
    --out results/nano_proxy/W2_nano_low_fine
  ```
  and the same for `data/W2_nano_min` with `--out results/nano_proxy/W2_nano_min_fine`, in 4 shards merged with
  `scripts/merge_shards.py` (the same rows as an unsharded run). PlanCert K = 16 is reported only.
- **Comparison with Haiku.** Haiku's replay is the frozen one of Table `tab:w2` (`results/W2_fine`: same seed, n, R,
  N and unit order), so repetition r at n draws the same calibration units in both. Before scoring, a few repetitions
  are re-run on `data/W2` with the current code and must reproduce the rows of `results/W2_fine_raw.csv`; if they do
  not, Haiku is replayed again with the current code and that replay is used (both reported). If units are dropped from
  an arm, Haiku is replayed on that arm's units (same seed and settings) and the arm is compared with that replay.
- **Hypothesis H12 (confirmatory), decision rules fixed now, for each arm separately:**
  - **(a) validity:** PlanCert K = 8 violates the recall and precision targets (against Opus) at a rate of at most
    0.130 at every n (400, 800, 1,600), the H1 rule. *Fails* at any n above that.
  - **(b) the fixed thresholds violate:** B2 (reject below 0.2, accept at 0.8 or above, on each predicate) uses no
    labels, so its plan is the same in every repetition and at every n; its population recall or precision against Opus
    is below 0.9. *Fails* if B2 meets both targets.
  - **(c) cost:** PlanCert K = 8's mean total cost with the arm's proxy is above its mean total cost with Haiku at
    every n: the 95% percentile bootstrap interval of the paired difference (arm minus Haiku over the 400 repetitions,
    10^4 resamples, seed 20261105) lies above 0. *Fails* at any n where it does not.
- **Informativeness rule (fixed now).** An arm counts as a *weaker* proxy only if its AUC against Opus, averaged over
  the two predicates, is at least 0.05 below Haiku's. AUC is the Mann-Whitney AUC with ties counted as one half
  (`scripts/make_w2_h7h8.py::auc`, as H11), over the arm's units, unrounded. Haiku's AUCs on all 4,176 units are
  0.9737 (`personal_attack`) and 0.9289 (`content_dispute`), mean 0.9513, so an arm is weaker only if its mean is at
  most 0.9013 (if units are dropped, Haiku's AUCs are recomputed on the arm's units). For an arm that is not weaker,
  H12 is reported as "not informative" (as H6 (b) was): its numbers are still reported, and no other model or setting is
  picked after the result.
- **Reported regardless, per arm:** the AUC per predicate and their mean; every cell (violation rate with its Wilson
  interval, total cost, fallback rate) for PlanCert K = 8 and K = 16, B1, B2, B4, B6 and B7; PlanCert K = 8's total
  cost against B1 (its mean cost as a share of B1, with its bootstrap interval) whatever the verdicts; the paired cost
  difference from Haiku; the hindsight-best execution cost; the mean tokens and $ per call, the stage cost and the
  spend; the units dropped; the model snapshot the API reports.
- **Expectation written down before the calls:** validity should hold by Theorem 4.4 whatever the proxy's quality.
  H11's `gpt-6-luna` ranked as well as Haiku, so `gpt-5-nano` at low effort may also be too strong to count as weaker;
  at minimal effort, without reasoning, it is more likely to be. For a weaker arm, PlanCert should cost more than with
  Haiku; whether B2 violates depends on how the model sets its confidence as much as on how well it ranks.

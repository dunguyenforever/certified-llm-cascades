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

## 6. Amendment, 2026-11-25: W4 design and calibration sizes (before the full W4 oracle pass)
Written after the W4 pilot below and before the full oracle pass was submitted. The git commit that adds this
section is the timestamp. Nothing in §1–§5 changes; this fixes what §1 left open for W4.

- **Data:** Rotten Tomatoes critic reviews, Kaggle `andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews`
  (v4), the Reviews join of FDJ and SemBench. One predicate, `same_movie_same_verdict`: both reviews are about the
  same movie and both are favorable or both unfavorable. Each record shows the movie title and the review text.
- **Universe:** 10 movies drawn at random (seed 20261126) from the 5,938 with at least 60 reviews of 40–1,000
  characters; 30 reviews per side per movie; L = R = 300 reviews, N = 90,000 pairs. IDs in `workloads/W4/records.csv`.
- **Stages:** proxy = cosine similarity of `sentence-transformers/all-MiniLM-L6-v2` embeddings of
  "Movie: title. Review: text", clipped to [0, 1], run locally, stage cost 0. The clip (instead of (cos + 1) / 2)
  was chosen on fake data before any real label existed, so that the join grid's reject thresholds can bite.
  Oracle = `claude-opus-5-5`, yes/no, effort low, one cached run per pair (prompt in `workloads/W4/prompts.json`).
- **Second label:** the gold label (same movie id and same Rotten Tomatoes `scoreSentiment`) is kept as
  `oracle2`. Validity is still measured against Opus; the gold label is used only to report oracle variation.
- **Calibration sizes:** n ∈ {1,800, 7,200, 14,400} sampled pairs = 2%, 8% and 16% of N, the same fractions of N as
  simulation setup B (20k, 80k, 160k of 1M). Not tuned on the pilot. All other settings as §2 (δ = 0.1,
  τ_R = τ_P = 0.9, R = 400, seed 20261105, f = 0.3, ε = 0.02, K = 8 headline and 16 ablation, label_mode all),
  with the join grid `StageGrid.uniform(0.6, 0.5, 0.05)` (153 plans) of setup B.
- **Hypotheses on W4:** H1 (every W4 cell), H2 (B6 in at least one W2 or W4 cell) and H6 exactly as frozen in §3.
- **Replay:**
  ```
  python scripts/run_replay.py data/W4 --grid join --ns 1800,7200,14400 --R 400 --K 8,16 --labels all --out results/W4_join
  ```
- **Pilot that came before this amendment:** 1,000 random pairs (seed 20261126), $1.07, 477 input / 12 output
  tokens per call. Gold base rate on the universe π = 0.0568 (5,112 pairs). Opus vs gold on the pilot: agreement
  0.988 (TP 55, FP 3, FN 9, TN 933); the 12 disagreements are lukewarm reviews. Opus said yes to 0 of the 896
  different-movie pilot pairs. Proxy AUC vs gold 0.977 (same movie 0.999; verdict within a movie 0.506).
  The pilot pairs are part of the universe.

## 7. Amendment, 2026-11-26: second oracle run (H8) and three-stage cascade (H7) on W2 (before either pass)
Written before any call of the second Opus run or of the middle model was submitted; the creation times of
those batches are logged in `data/W2_run/batches.jsonl` and by the Message Batches API. Nothing in §1–§6
changes; §3 listed H7 and H8 as not tested, and this section adds them. Both reuse the frozen W2 universe
(the same 4,176 conversations, prompts, effort low, structured output) and run on key `account1` only.

- **Second oracle run (H8).** `claude-opus-5-5` again with the oracle prompt, once per (predicate, unit),
  8,352 calls (`run_w2_wiki.py --key account1 submit --role oracle2 --set all`). Stored as `oracle2`.
  - Replay (thresholds chosen with run-1 labels, as in the frozen run; violations scored also against run 2):
    ```
    python scripts/run_replay.py data/W2_o2 --grid fine --ns 400,800,1600 --R 400 --K 8 --h8 \
      --methods "B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8" --out results/W2_h8_fine
    ```
  - **H8:** in every n, PlanCert K = 8's violation rate against run 2 is at most 0.130 (the H1 rule).
    Reported regardless: run-1/run-2 agreement and Cohen's kappa per predicate, |Y*| under each run, and every
    method's violation rate against both runs.
- **Three-stage cascade (H7).** Middle model `claude-sonnet-5-5` with the proxy (confidence) prompt, once per
  (predicate, unit), 8,352 calls (`--role middle`). Its stage cost is its measured mean $ per call divided by
  Opus's, as for Haiku.
  - Universes, all with the same oracle (run 1): `data/W2_HS` = Haiku -> Sonnet -> Opus, `data/W2_H` =
    Haiku -> Opus, `data/W2_S` = Sonnet -> Opus.
  - Grid: the full fine grid would give 170^4 plans for the three-stage universe, so all three use one smaller
    per-stage grid, `three` = `StageGrid([.1, .2, .4], [.6, .8, .9])` (16 pairs per stage, B2's (0.2, 0.8)
    included): 256 plans for W2_H and W2_S, 65,536 for W2_HS. Not tuned on data.
  - Replay: n = 400 / 800 / 1600, R = 400, seed 20261105, methods B1, B2, B4, B6, B7, PlanCert K = 8, other
    settings as §2. `python scripts/run_replay.py data/W2_HS --grid three ...` (likewise W2_H, W2_S).
  - **H7 (a), validity:** PlanCert K = 8's violation rate on W2_HS is at most 0.130 at every n.
  - **H7 (b), cost:** PlanCert K = 8's mean total cost on W2_HS is below its mean total cost on W2_H at at least
    one n. *Fails* otherwise. We report the hindsight execution cost of all three universes, which separates
    what the middle stage can save from what certifying the larger plan space costs.
  - Expectation written down before the pass: Sonnet costs about half of Opus per call and Haiku is already
    strong (AUC 0.97 / 0.93), so the middle stage has little room; H7 (b) may well fail. We report it either way.
**Deviation noted after the passes (2026-11-26, before any H7/H8 replay was run).** The batches returned all
8,352 second-run Opus labels. For Sonnet, 3 of 8,352 requests stopped at max_tokens = 2000. They were resent as
direct calls with max_tokens = 8000 (`run_w2_wiki.py retry`); two returned a score. The third
(`personal_attack`, conversation 303236895.126939.126761) hit the cap again at 8,000
and at 32,000 tokens. It is exported with score 0.5 (`export --defer-failed`), which no level of the `three`
grid accepts or rejects, so the unit passes to the oracle as a real cascade would after a failed stage call;
this choice was made before any replay. The H7 universes therefore have 8,351 real Sonnet scores and one
pass-through.

## 8. Amendment, 2026-11-26: second oracle family (H9) on W2 (before any call of the new model)
Written before any call of the OpenAI model below was submitted, smoke test included; the creation times of its
batches are returned by the Batch API and logged in `data/W2_run/openai_batches.jsonl`. Like §7, this amendment is
not committed before the pass; its record is this date. Nothing in §1–§7 changes; this answers the professor's
open item P2 ("a different oracle family") with the frozen W2 universe, prompts and Haiku scores.

- **Model.** OpenAI `gpt-6.2-sol`, which the provider describes as its go-to model for everyday work (its flagship
  is `gpt-6.2-astra`). The API may report a dated snapshot behind the alias; it is recorded for every answer, and
  any other model name in a response makes that answer count as missing. Reasoning effort `low` (Opus ran at
  effort low; this model rejects `none`). Structured output with the same strict JSON schema as the Opus oracle,
  `{"answer": boolean}`. Same system prompt, question and oracle instruction as the Opus oracle
  (`workloads/W2/prompts.json`), up to 4,000 output tokens. Prices read from the provider's pricing page on
  2026-11-26: $2.00 / $10.00 per 1M input / output tokens and $0.10 for cached input; the Batch API at half. Run on
  the user's OpenAI account (key line `OPENAI_API_KEY` in `api_keys.txt`).
- **Revision made the same day, before any call:** this section first named `gpt-6.2-astra`. The account has a
  hard credit of $50, and at astra's Batch price the 8,352 inputs alone (about 1,241 tokens each, as for Opus)
  would cost about $42, so the model was changed to `gpt-6.2-sol` and the budget rule below was added.
- **Cost pilot (written before it was run, 2026-11-26).** Before the model is final, 20 direct calls each go to
  `gpt-6.2-sol`, `gpt-6.1-sol` and `gpt-5.5-2026-04-23` (the first 10 pilot units, both questions, effort low,
  standard prices; `scripts/run_w2_openai.py costpilot`), to measure tokens and dollars per call only. The pilot
  prints no answers, and its answers are not compared with Opus or with each other before the model is chosen; they
  are never used. The choice among the three may depend only on cost, budget and the provider's description of the
  models. Its spend counts toward the $40 budget. If the chosen model is not `gpt-6.2-sol`, the Model bullet above
  is changed and the change is noted here.
  - *Result (tokens and dollars only):* 60 calls, 0 failed, $0.17. OpenAI's tokenizer counts 0.575 of Opus's tokens
    on the same 20 requests (mean 706 against 1,228; Opus's mean over all 8,352 is 1,241), so a full pass averages
    about 714 input tokens per call. Output tokens per call: `gpt-6.2-sol` 12 (no reasoning), `gpt-6.1-sol` 14,
    `gpt-5.5-2026-04-23` 66 (48 reasoning). No cache hits. Projected full pass at Batch prices: $6.5 / $6.5 / $23.2,
    or $8.0 / $8.0 / $26.9 if every input token were also billed as a cache write.
  - *Choice (2026-11-26, by the user, on cost):* `gpt-6.2-sol`, as in the Model bullet; nothing above changes.
    The pilot answers were not looked at; they are excluded from the pass and the export (`NOT_PASS` in the runner).
- **Deviation (2026-11-26, before any answer of the pass existed).** The first batch (2,000 requests) was rejected
  at validation by the provider's enqueued-token limit for this model on the account (1,350,000 input tokens); no
  request ran and none was billed. Batches are now sized to at most 1,100,000 estimated input tokens (about 1,500
  requests; Opus's measured input tokens times 0.575, plus 5%) and sent one at a time, the next one when the last
  has finished (`scripts/run_w2_openai.py wait --auto`). A request goes by batch at most three times, then by
  `retry`. The budget guard now projects every request still missing before each batch. Nothing else changes.
- **Calls.** Once per (predicate, unit) on all 4,176 units: 8,352 requests, Batch API (24 h window), chunks of
  2,000 (`scripts/run_w2_openai.py submit`), ordered by unit so that the two questions about one conversation are
  adjacent (they share the system prompt and the conversation as a prefix, which the provider's prompt cache may
  bill at the cached rate). A smoke test of 20 direct calls (the first 10 pilot units, both questions) comes first;
  it checks the endpoint and parameters (Chat Completions; the Responses endpoint if the model refuses that one) and
  measures tokens per call, and its answers are not used.
- **Budget (rule fixed now).** At most $40 of the $50 credit is spent. Before each `submit`, the runner projects
  the total from the measured calls, charging every uncached input token at 1.25x (the caching guide's write price,
  which the usage report does not show); it refuses to send if the projection exceeds $40. The first `submit` sends
  one chunk of 2,000; the rest go only after that chunk's real cost per call is measured. If the budget stops the
  pass before every request is answered, H9 is reported as not tested, with the spend and the reason.
- **Failures (rule fixed now).** Requests that error, hit the token cap, refuse or do not parse are resent by
  `submit` up to two more times, then as direct calls with up to 16,000 output tokens (`retry`), within the budget. A unit that still
  lacks an answer on either predicate is left out of both H9 universes (`export --drop-missing`), and the count is
  reported. The Opus-based W2 results are not touched.
- **Universes** (`python scripts/run_w2_openai.py export`, then `scripts/build_universe.py`):
  `data/W2_gpt` = Opus run 1 as the oracle, Haiku proxy, the new model as `oracle2`;
  `data/W2_gptref` = the new model as the oracle, Haiku proxy (stage cost = Haiku's mean $ per call divided by
  the new model's).
- **Replays** (fine grid, n = 400 / 800 / 1600, R = 400, seed 20261105, other settings as §2):
  ```
  python scripts/run_replay.py data/W2_gpt --grid fine --ns 400,800,1600 --R 400 --K 8 --h8 \
    --methods "B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8" --out results/H9/W2_gpt_fine
  python scripts/run_replay.py data/W2_gptref --grid fine --ns 400,800,1600 --R 400 --K 8 \
    --methods "B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8" --out results/H9/W2_gptref_fine
  ```
- **H9 (a), cross-family validity.** With plans chosen on the Opus labels, as in the frozen run, and executed and
  scored with the new model (in the oracle stage and as the reference, as for H8), PlanCert K = 8's violation rate
  is at most 0.130 at every n. *Fails* at any n above that.
- **H9 (b), validity with the new oracle.** With the new model as the oracle and the reference throughout
  (thresholds chosen on its labels), PlanCert K = 8's violation rate is at most 0.130 at every n (the H1 rule).
- **Reported regardless:** per-predicate agreement and Cohen's kappa between Opus and the new model; |Y*| under
  each and the agreement on Y* membership; every method's violation rate against both oracles in (a), with the size
  of the misses; every cell of (b) (violation, total cost, fallback) and its hindsight cost; the new model's mean
  dollar cost per call and the total spend.
- **Expectation written down before the pass:** a different family will agree with Opus less than a second Opus
  run did (97.8% / 97.1%). In (a), units sent to the oracle get the new model's answer, so errors come only from
  Haiku's confident decisions, which were calibrated against Opus; (a) can fail if the new model disagrees with
  Opus on those units, which would say more about the oracles than about the method. (b) should hold by
  Theorem 4.4. We report both either way.

## 9. Amendment, 2026-11-27: W5, a filter and a join in one plan (before any W5 model call)

*Copied verbatim on 2026-11-27 from the dated original `amendments/2026-11-27_W5.md` (SHA-256 `ba9533cc393953a16d38fa7db715201e85a569934cea12e5b885fe2075b2bb32`, the hash the runner recorded in `data/W5_run/amendment.sha256` before the first call). Its hypothesis is H10.*

Written on 2026-11-27 at 15:12 (UTC−5), before any W5 call was sent, smoke test included. The creation time of
every W5 request is logged in `data/W5_run/batches.jsonl` and `data/W5_run/smoke.jsonl`, and by the Message Batches
API. The SHA-256 of this file is printed by `scripts/run_w5_filter.py` before its first call and stored in
`data/W5_run/amendment.sha256`; this file is not changed after that. Nothing in `HYPOTHESES.md` §1–§8 changes.

**Why.** W2 certifies two filters and W4 one join; no real workload certifies a filter and a join in one plan.
W5 does, on W4's cached universe: the join labels and embedding scores are W4's, unchanged, and only the filter is new.

### Workload
- **Units:** W4's N = 90,000 pairs (300 left × 300 right Rotten Tomatoes reviews, 10 movies;
  `workloads/W4/records.csv`).
- **Plan, in execution order:** (1) filter `mentions_acting` on the left review, (2) W4's join predicate
  `same_movie_same_verdict`. A pair is in Y* when Opus says yes to both. The order is fixed (filter first) and
  not searched.
- **Filter question:** "Does the review comment on the acting or on the actors' performances?" The record shown
  is the left review as in W4 (movie title and review text). Prompts: `workloads/W5/prompts.json`.
- **Filter models:** oracle `claude-opus-5-5`, yes/no JSON (`{"answer": bool}`), up to 4,000 output tokens;
  proxy `claude-haiku-5-5`, confidence JSON (`{"confidence_yes": 0–100}`, divided by 100; the proxy instruction
  of W2), up to 2,000 output tokens. Both at effort low with structured output, one cached run per left review
  (300 calls each), Message Batches API.
- **Join stages:** W4's, unchanged: MiniLM cosine (stage cost 0), then the cached W4 Opus label (cost 1).

### Calls and budget
- A smoke test of 5 direct calls per model (the first 5 left reviews) checks parameters and measures tokens; the
  runner prints a projection for the full pass (300 + 300 calls at Batch prices). Smoke answers are not used and
  are not looked at for any design choice.
- Approved budget about $1; hard cap $5. If the projection exceeds $5 the runner stops before submitting.
- Requests that fail (error, refusal, max_tokens, parse) are resent once by batch, then as direct calls with up to
  16,000 output tokens. A review still without an answer is exported with proxy score 0.5 (never decided by the
  `three` grid, so it passes to the oracle) if only the proxy is missing; if the Opus label is missing, W5 is
  reported as not complete, with the count.

### Cost accounting
- **Unit:** one W4 Opus join call = 1, i.e. the mean Batch $ per W4 Opus call, $0.00106911 (from W4's usage:
  42,739,800 input and 1,074,027 output tokens over 90,000 calls). The join's oracle cost is 1 and its embedding
  stage 0, as in W4.
- **Filter, per review:** c_O = mean Batch $ per Opus filter call ÷ $0.00106911, and c_H likewise for Haiku, both
  measured on the full pass and written into `workloads/W5/all/spec.json`.
- **Filter, per pair (execution):** the universe stores the filter per pair, with stage cost c_H / 300 and oracle
  cost c_O / 300. This is exact: every left review is in exactly 300 pairs, and all of them get the same filter
  decision (same score, same threshold, same cached label), so a plan's execution cost on the 90,000 pairs equals
  one Haiku call per review plus one Opus call per review the plan sends to the oracle, plus the join's cost on the
  pairs the filter keeps. B1 = 300·c_O + (number of pairs whose left review Opus accepts).
- **Labels (`--labels rows`):** a calibration sample of n pairs (with replacement, as in W4) is labeled by Opus on
  the join for every sampled pair (cost 1 each, as `label_mode="all"`), and on the filter once per **distinct** left
  review in the sample (cost c_O each). The filter is never labeled twice for the same review. The join is labeled
  for every sampled pair even when the filter label is no (conservative, as in W4).
- Total cost = execution cost on all 90,000 pairs + label cost, divided by B1, as in §2 of `HYPOTHESES.md`.

### Replay (fixed now)
- Grids: filter `three` = `StageGrid([.1, .2, .4], [.6, .8, .9])` (16 pairs, the H7 stage grid), join `join` =
  `StageGrid.uniform(0.6, 0.5, 0.05)` (153 pairs): 2,448 plans. The 48-pair `coarse` filter grid (7,344 plans) was
  timed first on a fake W5 universe (W4's join plus a random filter, no model output): 1 + 1 repetitions at
  n = 1,800 and 28,800 took 1.3 s and 31 s per repetition (all methods) with `three`, 3 s and 66 s with `coarse`,
  which projects to about 1.6 h and 3.3 h of wall time on 4 shards for the full replay. The rule was coarse only if
  it fits in 2 h, so `three` is used. B2's (0.2, 0.8) is in `three`; on the join grid it maps to the nearest levels,
  as in W4.
- n ∈ {1,800, 7,200, 14,400, 28,800} pairs (2%, 8%, 16%, 32% of N; the first three are W4's), R = 400,
  seed 20261105, τ_R = τ_P = 0.9, δ = 0.1, f = 0.3, ε = 0.02, betting tests, intersection-union rule.
- Methods (as W4's table): B1 oracle, B2 fixed, B4 even split, B6 posterior, B7 grid LTT, PlanCert frontier K = 8
  (headline) and K = 16, PlanCert fixed-seq IUT.
  ```
  python scripts/run_replay.py data/W5 --grid three,join --ns 1800,7200,14400,28800 --R 400 --K 8,16 \
    --labels rows --methods "B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16;PlanCert fixed-seq IUT" \
    --out results/W5/W5_filter_join
  ```
  run in 4 shards (`--shard k/4`) and merged with `scripts/merge_shards.py`, which gives the rows of one unsharded run.

### Hypotheses on W5 (decision rules fixed now)
- **H10 (a), validity.** In every n, each PlanCert method (K = 8, K = 16, fixed-seq) violates at a rate ≤ 0.130
  (δ + 2·SE at R = 400, the H1 rule). *Fails* if any cell exceeds it.
- **H10 (b), against B1.** PlanCert K = 8's mean total cost is below 1 (the cost of B1) at at least one n.
  *Fails* otherwise.
- **H10 (c), against B4.** PlanCert K = 8's mean total cost is below B4's at at least one n and at most B4's + 0.01
  at every n. Reported with the paired mean saving (B4 − PlanCert)/B4 and its 95% paired-bootstrap CI (10,000
  resamples) at every n. *Fails* otherwise.
- **H10 (d), label share.** At the largest n at which PlanCert K = 8 certifies (no oracle fallback) in at least half
  the repetitions, calibration labels are more than 25% of its total cost (the first part of H6). *Fails* otherwise;
  not testable if no n certifies in half the repetitions. The second part of H6 is not repeated: with
  ρ = execution cost / B1, "labels ≥ (1 − ρ)·B1" is the same statement as "total cost ≥ 1", so it cannot fail.
  Instead the break-even sample size (the n at which the label cost alone equals B1 − PlanCert's mean execution
  cost) is reported.
- Reported regardless: the filter's Opus base rate and the Haiku AUC against it, |Y*|, the hindsight-best execution
  cost of the grid, the mean number of distinct left reviews per calibration sample, every method's violation, cost
  and fallback rate, and the split of PlanCert's cost into filter execution, join execution and labels.
- Expectation written down before the pass: W4 alone gave PlanCert K = 8 total costs 0.73 / 0.18 / 0.26 of its B1 at
  the first three n. With a filter in front, B1 shrinks to the pairs the filter keeps, so labels weigh more against
  it, and n = 28,800 may exceed B1 on labels alone; H10 (b) is expected to hold at 7,200 and (d) to bite at 28,800.

## 10. Amendment, 2026-11-27: a language-model proxy from a second family on W2 (before any call of the new proxy)

*Copied verbatim on 2026-11-27 from the dated original `amendments/2026-11-27_gpt_proxy.md` (SHA-256 `a5f0f1bfc70b950086be6413571871c02e2ed49dd8496dcc983ddf4b2c7f4bdf`). That file was written at 15:09, three minutes before the W5 amendment, and also names its hypothesis H10; the paper and the outputs call it **H11** so that each label is unique. The decision rule is unchanged.*

Written before any call for this study, smoke test included. Like §7 and §8 of `HYPOTHESES.md`, it is not committed
before the pass; its record is this date and the creation times the Batch API returns for its batches (logged in
`data/W2_run/openai_proxy_batches.jsonl`). Nothing in `HYPOTHESES.md` changes. This answers the review item "a second
proxy family that is a language model": the weak W2 proxies (`all_weak`, `all_weakest`) and the W4 proxy are
embeddings, and the only language-model proxy so far is Claude Haiku.

- **Proxy.** An OpenAI model scores all 8,352 (predicate, conversation) pairs of W2 (4,176 units, both
  predicates), once each, through the Batch API (24 h window). Same system prompt, question and proxy instruction as
  the Haiku proxy (`workloads/W2/prompts.json`, `proxy_instruction`: confidence 0-100 that the answer is yes), the
  same strict JSON schema `{"confidence_yes": integer}`, up to 2,000 output tokens (as Haiku), reasoning effort
  `low` (as Haiku). The score is `min(100, max(0, confidence_yes)) / 100`. Runner:
  `scripts/run_w2_openai_proxy.py`; results stay in `data/W2_run/openai_proxy_results.jsonl` (git-ignored).
- **Oracle.** Unchanged: Claude Opus run 1 (`workloads/W2/all`, column `oracle`). No new oracle calls.
- **Model rule (fixed now).** `gpt-6-luna`, the cheapest tier of the provider's newest generation, the analogue of
  Haiku. If luna fails the smoke test (any of its smoke calls ends in an API error that the alternative
  endpoint does not fix, or returns no parseable answer), the proxy is `gpt-5-nano` instead, and the change is noted here. The API may
  report a dated snapshot behind the alias; any other model name makes that answer count as missing.
- **Smoke test (before any batch).** 10 direct calls per model (the first 5 pilot units, both predicates) on
  `gpt-6-luna`, `gpt-5-nano` and `gpt-6.2-sol`, at standard prices, about $0.05 in total. It checks the endpoint
  and parameters and measures tokens and dollars per call. Smoke answers are recorded with batch id `smoke` but are
  not printed, not read for quality, and never used; the choice of model follows the rule above only.
- **Prices** (developers.openai.com/api/docs/pricing, read 2026-11-27, $ per 1M tokens, input / cached input /
  output): `gpt-6-luna` 0.10 / 0.01 / 0.50 (Batch 0.05 / 0.005 / 0.25); `gpt-5-nano` 0.05 / 0.005 / 0.40 (Batch
  0.025 / 0.0025 / 0.20); `gpt-6.2-sol` 2.00 / 0.10 / 10.00 (Batch 1.00 / 0.05 / 5.00).
- **Budget (rule fixed now).** The user approves a cap after the smoke test and the cost quote; nothing is
  submitted before that (the runner's `BUDGET_USD` is 0 until then, which blocks `submit`). Before each batch the
  runner projects the total of this study (spent + conservative cost per call times the requests still missing,
  uncached input charged at 1.25x as a cache write) and refuses to send above the cap. If the cap stops the pass,
  the hypothesis below is reported as not tested, with the spend and the reason.
- **Failures.** As §8: a request that errors, hits the token cap, refuses or does not parse is resent by batch up to
  two more times, then as a direct call with up to 16,000 output tokens. A unit still lacking a score on either
  predicate leaves the universe (`export --drop-missing`), and the count is reported.
- **Universe.** `workloads/W2/all_gptproxy` (IDs, Opus labels and the new scores only), built into
  `data/W2_gptproxy` with `scripts/build_universe.py`. Columns `oracle` (Opus run 1) and `proxy_gpt`. **Proxy stage
  cost** = the new model's measured mean $ per call (as billed: Batch prices, reported usage) divided by Opus's
  $0.00299 per call (the mean over its 8,352 W2 calls; `oracle_cost` = 1).
- **Replay** (fine grid, n = 400 / 800 / 1600, R = 400, seed 20261105, other settings as §2):
  ```
  python scripts/run_replay.py data/W2_gptproxy --grid fine --ns 400,800,1600 --R 400 --K 8 \
    --methods "B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8" \
    --out results/gpt_proxy/W2_gptproxy_fine
  ```
  run in 4 shards and merged with `scripts/merge_shards.py` (identical rows to an unsharded run).
- **Hypothesis (H10, confirmatory).** With the new proxy, PlanCert K = 8 violates the recall and precision targets
  at a rate of at most 0.130 at every n (400, 800, 1,600), the H1 rule. *Fails* at any n above that.
- **Reported regardless:** every cell (violation rate with its Wilson interval, total cost, fallback rate) for
  PlanCert K = 8 and B2, B4, B6, B7; cost against the Haiku proxy (Table `tab:w2`, same methods and n); the new
  model's mean tokens and $ per call, the stage cost, and the total spend; units dropped for missing scores.
- **Expectation written down before the pass:** validity should hold by Theorem 4.4 whatever the proxy's quality,
  since the guarantee does not depend on the scores. Cost depends on how well the scores separate Opus's yes from no;
  a smaller model of another family may separate them worse than Haiku, which would raise PlanCert's cost toward B1.

### Smoke test result, 2026-11-27 (tokens and dollars only; answers not looked at)
30 direct calls (10 per model, the first 5 pilot units x 2 predicates), 0 errors, 0 unparsed, $0.018 in total.
Chat Completions works for all three. Mean input 719 tokens per call (no cache hits).
- `gpt-6-luna`: output 77.8 tokens per call (58.6 reasoning); $0.000055 per call at Batch prices; full pass
  projected at $0.46 (conservative $0.54); stage cost 0.0185 (Haiku 0.0234). Passes the smoke rule.
- `gpt-5-nano` (reported as `gpt-5-nano-2025-08-07`): output 179.2 (160.0 reasoning); $0.000054; $0.45 ($0.49).
- `gpt-6.2-sol`: output 13.1 (no reasoning); $0.000785; $6.56 ($8.06).
By the model rule the proxy stays `gpt-6-luna`. Nothing is submitted until the user approves a cap.

### Approval, 2026-11-27
After the quote above, the user approved the pass with `gpt-6-luna` and no cap. `BUDGET_USD` in the runner is set to
$40 only as a guard against a pricing error; the expected spend is about $0.46. One pass, Batch API.

### Revision, 2026-11-27, while the batch was running and before any score of the pass was collected
The replay also runs PlanCert K = 16 (`--K 8,16`, adding `PlanCert frontier K=16` to the methods), because
Table `tab:w2` shows that row. It is reported only; H10 still concerns K = 8. Nothing else changes.

## 11. Amendment, 2026-11-29: a weaker small-model proxy on W2, two arms (H12) (before any call of this study)

*Copied verbatim on 2026-11-29 from the dated original `amendments/2026-11-29_weak_proxy.md` (SHA-256 `2986cc934eeeb5c46b9d0cabfcf83ee3b545c620d297205f2904249b74c06273`, the hash the runner recorded in `data/W2_nano_low_run/amendment.sha256` and `data/W2_nano_min_run/amendment.sha256`). The original was committed in `7420ed0` (2026-11-29 10:33:51 −0500) before the first call of the study. Its hypothesis is H12.*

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

## 12. Amendment, 2026-11-29: W6, W4's join with more reviews per movie and a Haiku pair proxy (before the full W6 pass)

*Copied verbatim on 2026-11-29 from the dated original `amendments/2026-11-29_W6.md` (SHA-256 `d602e0cc5259314fef5291d38c4c2c647f618f175b9008eca81d7d6539114d01`, the hash the runner recorded in `data/W6_run/amendment.sha256`). The original was committed in `b707755` (2026-11-29 10:56:34 −0500), after the W6 pilot and before the first full-pass request. Its hypothesis is H13. That commit was rewritten on 2026-11-30, with its dates, message and amendment unchanged, only to replace a local folder path in 13 files of `results/W6/pilot_sim/`; before that its hash was `dd61bef`.*

Written on 2026-11-29 (UTC−5) after the W6 pilot and before any request of the full pass was sent. The pilot's
2,000 requests went out in one batch at 10:31 (`msgbatch_01Q6euXASVBjd3Km4m5EXLgD`), after a smoke test of 4 direct
calls at 10:31. Their creation times are logged in `data/W6_run/batches.jsonl` and `data/W6_run/smoke.jsonl`, and by
the Message Batches API. `scripts/run_w6_reviews.py seal` stores the SHA-256 of this file in
`data/W6_run/amendment.sha256`. The runner refuses every full-pass request unless this file is unchanged since then
and committed with the same text; the commit it found is written to `data/W6_run/amendment_commit.txt` before the
first full-pass request. This file is not changed after that. Nothing in `HYPOTHESES.md` §1–§10 changes. The
hypothesis is H13 (H12 is the weak-proxy amendment of the same day).

**Why.** This is item #7 of the professor's list (TODO H3): a workload where certification clearly pays. W4 pays at
n = 7,200 and 14,400 but not at 1,800: PlanCert K = 8 certifies in 135 of 400 runs there and costs 0.726 of B1
(`results/W4_join_raw.csv`). W5 never pays (H10 (b)). W6 is W4's join with a higher positive rate, from the same crawl,
so that a sample of 1,800 pairs holds about twice W4's matches. A second arm adds a cheap language-model stage, which
is the only way execution can go below the share of same-movie pairs.

### Workload
- **Data, predicate and prompts:** W4's. These are the Rotten Tomatoes reviews of Kaggle
  `andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews` (v4), with W4's review filter (40–1,000 characters,
  verdict POSITIVE or NEGATIVE, duplicates dropped), W4's predicate `same_movie_same_verdict`, W4's system prompt and
  oracle instruction, and W4's record format (movie title and review text).
- **Universe:** 4 movies drawn at random (seed 20261129) from the 1,902 movies outside W4 with at least 150 usable
  reviews. W4's 10 movies are excluded.
  - The movies: *Lakeview Terrace*, *Frozen II*, *Lara Croft Tomb Raider: The Cradle of Life* and *Suicide Squad*
    (2016).
  - 75 reviews per side per movie, so L = R = 300 reviews and N = 90,000 pairs, of which 22,500 (0.25) are same-movie
    pairs (W4: 0.10).
  - The gold label (same movie id and same Rotten Tomatoes `scoreSentiment`) is positive for 13,331 pairs
    (π = 0.148).
  - IDs are in `workloads/W6/records.csv`; prompts in `workloads/W6/prompts.json`; runner `scripts/run_w6_reviews.py`.
- **Stages, every pair:**
  - (1) the MiniLM cosine of W4 (`all-MiniLM-L6-v2` on "Movie: title. Review: text", clipped to [0, 1]), run locally
    at stage cost 0;
  - (2) `claude-haiku-5-5`, confidence 0–100 divided by 100, with W2's proxy instruction and JSON schema
    (`{"confidence_yes": integer}`), up to 2,000 output tokens;
  - (3) the oracle `claude-opus-5-5`, yes/no with W4's prompt and schema (`{"answer": boolean}`), up to 4,000 output
    tokens.
  - Both models run at effort low with structured output, one cached run per pair, through the Message Batches API.
  - The gold label is kept as `oracle2`. Validity is measured against Opus; the gold label is used only to report
    oracle variation, as in W4.
- **Two arms on the same calls:**
  - **2s** = MiniLM → Opus, W4's plan family. Comparing it with W4 isolates the positive rate.
  - **3s** = MiniLM → Haiku → Opus, the three-stage cascade of H7.

### Pilot (run before this amendment)
- **Design:** 1,000 random pairs (seed 20261129, as `prepare` draws them), both models, one batch. All 2,000
  answers parsed. $1.174 was spent, smoke test included. The pilot pairs are part of the universe, as in W4.
- **Base rate:** Opus says yes to 127 pilot pairs (π = 0.127), and to 53.4% of the 238 same-movie pilot pairs.
- **Agreement with gold:** 0.963 (TP 115, FP 12, FN 25, TN 848). Opus said yes to none of the 762 different-movie
  pilot pairs.
- **Proxies against Opus:**
  - Haiku AUC 0.976 overall and 0.808 within a movie (0.77 to 0.94 across the 4 movies).
  - MiniLM AUC 0.940 overall and 0.527 within a movie; it separates same-movie from different-movie pairs with
    AUC 0.9997.
  - Haiku gave every different-movie pilot pair a score below 0.1.
- **What Haiku decides on same-movie pairs** at the levels of H7's `three` grid:
  - Accepting at 0.6, 0.8 or 0.9 decides 30%, 26% or 14% of them, with 5, 3 or 0 false accepts (out of 111 Opus
    negatives).
  - Rejecting below 0.1, 0.2 or 0.4 decides 30%, 47% or 65% of them, but loses 19, 36 or 51 of the 127 Opus positives
    (15% to 40% of recall). So with this grid Haiku can only save through accepts. At accept 0.8 the expected
    execution is about 0.19 of B1, against about 0.25 for the 2s arm.
- **Tokens and dollars (Batch prices):**
  - Opus: 482.8 in / 17.2 out tokens, $0.001138 per call.
  - Haiku: 500.8 in / 19.0 out tokens, $0.0000298 per call, so c_H = 0.0262 of an Opus call.
  - Projected total for the study: $105.1, pilot included. The approved figure was about $99; the cap is $126.

### Calls and budget
- **Full pass:** the 89,000 pairs not in the pilot, one Haiku and one Opus request each (178,000 requests). They go
  through the Message Batches API in chunks of 5,000, Haiku first, on the key `account1` only (a filter in the
  runner; no other key is ever tried).
- **Cap:** $126, pilot included. Before every submission the runner adds what was spent to every request still
  without a result, at the measured mean Batch $ per call, and sends nothing if the sum exceeds $126.
- **Credit:** if the account runs out, the runner stops and keeps every result. After credit is added to the same
  account, `run --set all` sends only the requests still missing.
- **Failures:**
  - A request that errors, hits its token cap, refuses or does not parse is resent by batch up to two more times.
    Results that failed for lack of credit, expired or were canceled do not count as tries.
  - After that it goes as a direct call with up to 16,000 output tokens (`retry`), within the cap.
  - A pair still without a Haiku score is exported with score 0.5. No level of the `three` grid accepts or rejects
    0.5, so the pair passes to Opus, as a real cascade would after a failed stage call.
  - A pair still without an Opus label makes W6 incomplete. H13 is then reported as not tested, with the count.

### Cost accounting
- **Unit:** one oracle call = 1 = the mean Batch $ per W6 Opus call over the pass.
  - MiniLM costs 0.
  - Haiku costs c_H = its mean Batch $ per call divided by the unit, measured on the full pass and written into
    `workloads/W6/all/spec_3s.json`.
  - B1 = 90,000.
- **Labels:** `label_mode="all"`. Opus labels every sampled pair at cost 1. The proxy scores are execution costs,
  charged on every pair a plan sends to that stage.
- **Total cost:** execution on all 90,000 pairs plus labels, divided by B1, as in §2 of `HYPOTHESES.md`.

### Universes and replay (fixed now)
- **Universes:** `python scripts/run_w6_reviews.py export` writes `workloads/W6/all` (IDs, labels and scores only).
  `scripts/build_universe.py` then builds `data/W6_2s` from `spec_2s.json` (MiniLM, then Opus) and `data/W6_3s` from
  `spec_3s.json` (MiniLM, then Haiku, then Opus).
- **Grids:**
  - **2s:** W4's `join` = `StageGrid.uniform(0.6, 0.5, 0.05)`, 153 plans.
  - **3s:** `join+three`, which keeps `join` on MiniLM and puts H7's `three` = `StageGrid([.1, .2, .4], [.6, .8, .9])`
    on Haiku: 153 × 16 = 2,448 plans.
  - Neither grid was tuned on the pilot. The 3s plan space contains the 2s plan space (Haiku skipped), so the arms
    differ only in the Haiku stage.
  - A per-stage grid is new in `scripts/run_replay.py` (`--grid join+three`); a name without `+` means what it meant
    before.
- **Settings:**
  - n ∈ {1,800, 7,200, 14,400}, W4's sizes (2%, 8%, 16% of N).
  - R = 400, seed 20261105. Both arms draw the same samples at each n, so they compare paired.
  - τ_R = τ_P = 0.9, δ = 0.1, f = 0.3, ε = 0.02, betting tests, intersection-union rule, K = 8 (headline) and 16.
  - Methods as W5: B1 oracle, B2 fixed, B4 even split, B6 posterior, B7 grid LTT, PlanCert frontier K = 8 and
    K = 16, PlanCert fixed-seq IUT.
  - Violations are also scored against the gold labels (`--h8`), as for W4; reported only.
- **Commands** (`scripts/run_w6_replay.sh`; the 3s arm in 4 shards merged by `scripts/merge_shards.py`, which gives
  the rows of one unsharded run):
  ```
  python scripts/run_replay.py data/W6_2s --grid join --ns 1800,7200,14400 --R 400 --K 8,16 --labels all \
    --seed 20261105 --h8 --log-plans --methods "$M" --out results/W6/W6_2s_join
  python scripts/run_replay.py data/W6_3s --grid join+three --ns 1800,7200,14400 --R 400 --K 8,16 --labels all \
    --seed 20261105 --h8 --log-plans --methods "$M" --shard k/4 --out results/W6/W6_3s_join_three.sk
  ```
  with `M="B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16;PlanCert fixed-seq IUT"`.
  Scoring: `python scripts/score_w6.py`.

### Hypothesis H13 (decision rules fixed now)
- **H13 (a), validity.** In both arms, at every n, each PlanCert method (frontier K = 8, frontier K = 16, fixed-seq
  IUT) violates at a rate of at most 0.130 (δ + 2·SE at R = 400, the H1 rule). *Fails* if any cell exceeds it.
- **H13 (b), certification clearly pays.** In the 3s arm, at every n, n = 1,800 included, PlanCert K = 8 certifies (no
  oracle fallback) in at least 85% of the 400 runs (340 or more). Its mean total cost is also at most 0.40 of B1,
  with the upper end of the 95% bootstrap interval of that mean (percentile, 10,000 resamples of the 400 runs, seed
  20261105) below 0.40. *Fails* at any n where either part fails.
- **H13 (c), the positive rate.** In the 2s arm at n = 1,800, PlanCert K = 8 certifies in more than 135 of the 400
  runs (W4: 135 of 400, 33.75%). Reported with both Wilson intervals. *Fails* otherwise.
- **Reported regardless:**
  - every cell of both arms (violation rate with its Wilson interval, against Opus and against gold; mean total
    cost; fallback rate) and the hindsight-best execution cost of each grid;
  - the **same-movie reference plan:** Opus on every same-movie pair, every other pair rejected, no labels. It costs
    0.25 of B1; its recall and precision are reported against Opus and against gold. It is outside the plan grids
    and the hypotheses: a rule that pairs reviews by movie title gets it without labels;
  - the paired difference in total cost between the arms for PlanCert K = 8 (3s − 2s) at every n, with a
    paired-bootstrap interval;
  - PlanCert K = 8's paired saving over B4 and B7 in each arm, with paired-bootstrap intervals (10,000 resamples);
  - the split of PlanCert K = 8's cost into execution and labels, and the label share;
  - Opus–gold agreement and Cohen's kappa, Opus yes on different-movie pairs, and the AUCs of Haiku and MiniLM
    against Opus (overall and within a movie);
  - tokens and $ per call, c_H and the total spend.

### The simulation behind X and Y
X = 85% and Y = 0.40 were fixed by the user on 2026-11-29 from this simulation, before the full pass.
- **Method:** `scripts/sim_w6_pilot.py` (output in `results/W6/pilot_sim/`). `scripts/make_synthetic.py pilotfit`
  builds 6 semi-synthetic universes per arm from `data/W6_run/pilot_fit.npz`: s0 uses the pilot as is, s1–s5 a
  bootstrap resample of the pilot pairs.
  - Each universe keeps W6's real pair structure, gold labels and MiniLM scores.
  - Opus labels are the gold labels passed through the pilot's Opus-vs-gold rates.
  - Haiku scores are drawn from the pilot's scores in the pair's class (same or different movie, times the Opus
    label), independently across pairs.
  - Each universe is replayed with R = 200 at the three n, on the grids above (B1 and PlanCert K = 8 only).
- **Result for PlanCert K = 8** (mean over the 6 universes, with min and max):

  | arm | n | certified | total cost / B1 |
  |---|---|---|---|
  | 2s | 1,800 | 0.967 (0.955–0.980) | 0.286 (0.277–0.294) |
  | 2s | 7,200 | 1.000 | 0.308 (0.303–0.312) |
  | 2s | 14,400 | 1.000 | 0.384 (0.382–0.387) |
  | 3s | 1,800 | 0.933 (0.920–0.940) | 0.266 (0.248–0.288) |
  | 3s | 7,200 | 1.000 | 0.256 (0.250–0.266) |
  | 3s | 14,400 | 1.000 | 0.332 (0.328–0.336) |

  The highest violation rate in any cell was 0.005. Hindsight-best execution cost: 0.207 for the 2s grid, 0.147 to
  0.158 for the 3s grid.
- **Why these values:** X = 85% leaves about 7 points below the lowest simulated certification rate, and Y = 0.40
  leaves about 0.06 above the highest simulated cost. The slack covers the pilot's sampling error beyond the
  bootstrap and the correlation between pairs that share a review, which the simulation ignores.

### Expectation written down before the pass
- **(a)** should hold by Theorem 4.4. The simulation's worst cell is 0.005.
- **(b)** is expected to hold with some margin. The binding cells are n = 1,800, where fallbacks (about 7% of runs,
  at cost 1.02) raise the mean, and n = 14,400, where labels alone are 0.16 of B1.
- **(c)** is expected to hold clearly: about 96% against W4's 34%.
- **The second stage gains little.** It cuts execution from about 0.25 to about 0.19 of B1, and only through Haiku's
  accepts: Haiku's rejects at the `three` levels lose too many matches.
- **The same-movie reference plan** (0.25, no labels) is expected to be cheaper than both arms at n = 7,200 and
  14,400, and close to the 3s arm at 1,800. This is reported as a limit of W6: on this join, most of the saving
  comes from a rule that a reviewer could write by hand.

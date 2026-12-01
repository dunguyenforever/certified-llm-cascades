# Experiment #8 protocol: BARGAIN's released library beside B4

Written on Nov 29, 2026, before any BARGAIN run.

## Library
- Source: github.com/ucbepic/BARGAIN (MIT), commit `3502b1a4ffa33ae5e5e99edecada8a127f222a58`. The commit is dated June 10, 2026, 18:15 PDT (June 11 UTC) and is titled "Add BARGAIN_PR for combined precision + recall guarantees (#1)".
- Downloaded on Nov 29, 2026, with `git clone` and `git checkout` into `external/BARGAIN-3502b1a/` in the project root, outside `plancert/`.
- Loaded by path from `plancert/scripts/bargain_adapter.py`.
  - The package's `__init__.py` and `models/GPTModels.py` are never run, so `openai` is never imported. It is not installed in this Python.
  - The runner deletes `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` from its environment, blocks imports of `openai` and `anthropic`, and makes every socket connection raise. No model can be called.
- Library code used unchanged: `process/BARGAIN_{PR,P,R,A}.py`, `bounds/betting_bounds.py`, `sampler/wor_sampler.py` and `models/AbstractModels.py`.

## Adapter
- `CachedProxy(Proxy)`: `proxy_func(unit_id)` returns `(answer, confidence)` from the cached score `s` in `[0, 1]`.
- `CachedOracle(Oracle)`: `oracle_func(unit_id, proxy_output)` returns `(proxy_output == y, y)`, where `y` is the cached oracle label.
- Both adapters use only the library's own `get_preds_and_scores`, `get_pred` and `is_answer_correct`. `verbose=False` turns off progress bars.

## Proxy yes/no rule (fixed before any run)
- **W2** (`proxy_haiku`, Haiku's confidence that the answer is yes, divided by 100):
  - answer = yes if `s >= 0.5`
  - confidence = `s` if yes, otherwise `1 - s`
- **W4** (`proxy_emb`, MiniLM cosine clipped to `[0, 1]`): the same rule.
  - answer = yes if `s >= 0.5`
  - confidence = `s` if yes, otherwise `1 - s`
  - Why: the rule uses no labels and is symmetric. It treats the score as P(yes), as the library's own binary proxy does (`GPTModels.get_bool_val_prob` returns the answer and its probability). The cosine is not calibrated, and no other cut-off is tried.
- Consequence:
  - `BARGAIN_P`, `BARGAIN_R` and `BARGAIN_PR` rank records by `x = a·c + (1 - a)(1 - c)`, where `a` is the answer and `c` its confidence. Under this rule `x = s` for any cut-off, so these three modes do not depend on the cut-off.
  - `BARGAIN_A` ranks by `c` and returns the proxy's answers, so only `BARGAIN_A` depends on it.

## Runs
- Settings: `delta = 0.1`, `target = 0.9`, R = 400, seeds 0–399.
  - Each run builds a new mode object with `seed = s`, which calls `np.random.seed(s)`, and then calls `process` on all records.
  - All other arguments are the library defaults.
- **W4** (`workloads/W4/all/same_movie_same_verdict.csv`, N = 90,000):
  - `BARGAIN_PR` and `BARGAIN_A`, which have no budget, once per seed
  - `BARGAIN_R` and `BARGAIN_P` with `budget = n` for n = 1,800, 7,200 and 14,400
- **W2**, each filter alone (`workloads/W2/all/personal_attack.csv` and `content_dispute.csv`, N = 4,176 each):
  - the same modes, with `budget = n` for n = 400, 800 and 1,600
- **B4 on each W2 filter alone:** the replay of `plancert.baselines.b4_even_split` on a one-predicate universe.
  - Inputs: predicate j of `data/W2`, the fine grid of 170 pairs, n = 400, 800 and 1,600, R = 400 and seed 20261105, as in the paper's W2 replay.
  - `PlanCert frontier K=8` runs on the same samples for context.
- **B4 on W4:** taken from `results/W4_join_raw.csv` (seed 20261105).

## Scoring (per run, against the cached oracle labels)
- **Yhat:**
  - P, R and PR: the returned index set
  - A: the records whose returned answer is yes
- **Recall, precision and accuracy** are computed on all N records.
  - The precision of an empty set is 1, as in the library's examples and our replay.
  - Accuracy is the share of the N records whose answer equals the oracle's.
- **Violation of the method's own guarantee:**
  - PR: recall < 0.9 or precision < 0.9
  - P: precision < 0.9
  - R: recall < 0.9
  - A: accuracy < 0.9
  - B4: recall < 0.9 or precision < 0.9
- **The paper's joint target is met** when recall >= 0.9 and precision >= 0.9.
- **Oracle calls:** every call of `oracle_func` the library makes during `process`.
  - The library caches answers per record, so P, PR and A never label a record twice.
  - `BARGAIN_R` draws its `budget` records with replacement and sends all of them, repeats included, so it makes exactly `budget` calls.
- **Labels:** the oracle calls made while the thresholds are chosen.
  - P and R: all calls
  - PR: the calls made before `t_P` is set (phases 1–2)
  - A: the calls through `is_answer_correct`
  - The remaining calls are execution: PR's phase 3 on `[t_R, t_P)` and A's final oracle pass.
- **Cost**, in oracle-call units as a fraction of B1 (N oracle calls on that operator), is `(oracle calls + proxy calls × proxy stage cost) / N`.
  - The proxy stage cost is 0.023354 on W2 and 0 on W4.
  - The library runs the proxy once on every record.
  - B4's cost is `(execution + labels) / B1`, as in the paper's replay.
- **Rates** carry Wilson 95% intervals.

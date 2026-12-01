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

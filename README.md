# PlanCert: certified cascade plans

This repository holds the code for the paper *Selection-Valid Recall and Precision Certificates for Semantic Query Plans* (PVLDB, under submission).

PlanCert chooses the thresholds of every cascade stage in a plan of semantic filters and joins. With probability at least 1 − δ over the calibration sample, the plan's result has recall ≥ τ_R and precision ≥ τ_P relative to the oracle plan.

## Layout

Section, proposition and theorem numbers refer to the submitted paper.

| Path | What it is |
|---|---|
| `plancert/universe.py` | Cached universe: oracle outputs, per-stage proxy scores, per-call costs. Save and load. |
| `plancert/plans.py` | Stage grids, cascade configurations, plan evaluation on samples and on the whole universe (§4.4), and the loss decomposition (Prop. 5.1). |
| `plancert/stats.py` | Signed-excess statistics (Prop. 4.1), sampling weights (§4.1), betting test (Thm. 4.2), and the Hoeffding and empirical-Bernstein ablations. Also a streaming test for anytime labeling (§4.4). |
| `plancert/select.py` | PlanCert (Alg. 1). Proposals on split A: grid frontier, or coordinate moves for large grids. Intersection-union certification on split B (Prop. 4.3). Union over candidates (Thm. 4.4) or the fixed-sequence variant (§4.4). Defaults f = 0.3, K = 8, ε = 0.02, as in every run of the paper. |
| `plancert/baselines.py` | B1 oracle, B2 fixed thresholds, B3 SUPG-style, B4 BARGAIN-style even split, B5 plug-in, B6 same-sample posterior, B7 grid Learn-then-Test. All are our constructions, not the original authors' code. |
| `plancert/replay.py` | Replay protocol (§7.3): common random numbers, Wilson intervals, paired bootstrap, H8 scoring against a second oracle run, and the hindsight optimum. |
| `scripts/build_universe.py` | Builds a universe cache from per-predicate CSVs of model outputs. |
| `scripts/make_synthetic.py` | Writes synthetic universes: §8 setups A and B, and a three-stage variant with a second oracle run. |
| `scripts/run_replay.py` | Runs every method on one universe and writes raw and summary CSVs. |
| `workloads/` | The real workloads as IDs, oracle labels and proxy scores, with prompts and data licenses; no conversation or review text. `workloads/usage.json` records the calls, tokens, dollars and batch times of every model pass. |
| `amendments/` | The dated originals of the amendments of Nov 27 (W5, H10; the second-family proxy, H11) and Nov 29 (a weaker proxy, H12; W6, H13), each written before its first model call; the two of Nov 29 were also committed before their calls. `HYPOTHESES.md` §9–§12 holds verbatim copies. |
| `sim/` | The original prototype scripts and their outputs, kept for provenance. No number in the paper comes from them except `sim/analytic.py` (closed-form numbers). `sim/toy_example.py` is the twelve-unit example of earlier drafts, which the paper no longer contains; `tests/test_exact.py` still checks it. |
| `tests/` | Exact checks (the twelve-unit example, Prop. 4.1, Prop. 5.1, weights) and Monte Carlo validity checks (Thm. 4.2, Thm. 4.4, the fixed-sequence variant of §4.4). |

## Install and test

```
python -m venv .venv        # then activate it: .venv\Scripts\activate (Windows) or source .venv/bin/activate
pip install -e .            # numpy, scipy and scikit-learn
python tests/run_all.py     # or: pip install -e .[test] && pytest
```

The full suite runs in about 15 seconds. Use a virtual environment: the scripts run `python -I`, which ignores packages installed with `pip install --user`. `pip install -e .[bargain]` adds tqdm, which BARGAIN's library needs, and `pip install -e .[runners]` adds the packages of the model runners. `requirements-lock.txt` lists the exact versions that reproduced the results.

## Paper tables

Every table file the paper inputs is a verbatim copy of a file in `results/tables/`, written by a script from stored outputs. No number is typed by hand. The paper inputs `tab:w2`, `tab:w4`, `tab:w5`, `tab:w6` and `tab:simA`; the rows marked *not in the paper* are supporting tables that the paper does not print.

| Paper table | File | Written by | Stored outputs it reads |
|---|---|---|---|
| `tab:w2` (W2) | `W2_table.tex` | `scripts/make_w2_table.py` | `results/W2_fine_*` |
| `tab:w4` (W4) | `W4_table.tex` | `scripts/make_w4_table.py` | `results/W4_join_*` |
| `tab:w2h9` (H9; *not in the paper*) | `W2_h9_table.tex` | `scripts/make_w2_h9.py` | `results/H9/*`, plus the universes `data/W2_gpt` and `data/W2_gptref` |
| `tab:simA` (setup A) | `simA_table_cut.tex` | `scripts/make_paper_tables.py` | `results/table4_{indep,corr}_*` |
| `tab:simB` (setup B; *not in the paper*) | `simB_table.tex` | `scripts/make_paper_tables.py` | `results/table6_*` |
| `tab:w5` (W5, filter then join) | `W5_table.tex` | `scripts/make_w5_table.py` | `results/W5/W5_filter_join_*` |
| `tab:w6` (W6, H13) | `W6_table.tex` | `scripts/make_w6_table.py` | `results/W6/W6_*` (scored by `scripts/score_w6.py`) |
| `tab:example` (one W2 run, step by step; *not in the paper*) | `results/example/trace_table.tex` | `scripts/trace_example.py` | `results/W2_fine_raw.csv`, `results/W2_fine_run.json` and the universe `data/W2` |

The scripts also write supporting tables that the paper does not print: `simA_table.tex` (with `tab:simAfine`), `W2_p2_table.tex` (`scripts/make_w2_p2_table.py`), `W2_h7_table.tex` (`scripts/make_w2_h7h8.py`), `simC_table.tex` (`scripts/make_simC_table.py`) and `W2_figure.tex` (`scripts/make_w2_table.py`). The prose reading files `sim*_reading.tex` in `results/tables/` were written by hand for earlier drafts, not by a script; their numbers were checked against the stored outputs on Nov 26, 2026.

Numbers quoted in the text come from: `sim/analytic.py` (the closed-form numbers of §4.5, §5 and §6), `results/gstar_check.md` (`scripts/check_gstar.py`: the Monte Carlo check of g* in §4.5), `results/hindsight_gap/summary.md` (`scripts/hindsight_gap.py`: the lower bound of Prop. 4.5 and the split of the gap to the hindsight optimum, both in §4.5), `results/P4_settings/summary.md` (`scripts/make_p4_settings.py`: Stretto's settings), `results/seeds/summary.md` (`results/seeds/summarize.py`: other seeds), `results/W5/hypotheses.txt` (`scripts/score_w5.py`), `results/nano_proxy/scores.txt` (`results/nano_proxy/score.py`: H12), `results/W6/H13_scores.txt` (`scripts/score_w6.py`: H13) and `results/bargain/summary_tables.md` (`scripts/summarize_bargain.py`: BARGAIN's library). The costs of the model passes are recorded in `workloads/usage.json`.

`make_paper_tables.py` also writes `simA_table.tex` (with the K = 16 row and the fine-grid table quoted in §8) and `compare.md` (original `sim/` numbers against the package). Each `*_run.json` next to a stored output records the arguments of the run that produced it.

## Reproduce

One command rebuilds every result from this repository alone (no model calls, no API keys, no third-party text):
```
bash scripts/reproduce_all.sh            # everything: a few hours on a 12-core machine
bash scripts/reproduce_all.sh tables     # only the tables and hypothesis scores, from the stored outputs (seconds)
bash scripts/reproduce_all.sh sims       # simulations, f/eps pilot, tables, g* check
bash scripts/reproduce_all.sh real       # every real-workload replay, then the tables
bash scripts/reproduce_all.sh bargain    # BARGAIN's released library beside B4 (needs the library, see below)
```
It builds each real universe from its export in `workloads/`, reruns every replay with the arguments recorded in its `*_run.json` (split into `JOBS` shards, default 6, then merged; the merged outputs equal an unsharded run), and rewrites `results/`. Then compare `results/tables/` with the paper's table files. The W2 hypotheses H1 to H4 are scored by `scripts/score_w2.py`, W4's by `scripts/score_w4.py`, H7 and H8 by `scripts/make_w2_h7h8.py`, H9 by `scripts/make_w2_h9.py`, H10 (W5) by `scripts/score_w5.py`, H11 (the `gpt-6-luna` proxy on W2; the export is `workloads/W2/all_gptproxy`) by `results/gpt_proxy/score.py`, H12 (the `gpt-5-nano` proxy at low and at minimal reasoning effort; the exports are `workloads/W2/all_nano_low` and `all_nano_min`) by `results/nano_proxy/score.py`, and H13 (W6; the export is `workloads/W6/all`) by `scripts/score_w6.py`. W5 is replayed with one grid per predicate (`--grid three,join`) and `--labels rows`, which charges the filter's oracle call once per distinct review in a sample. The weak-proxy universes of the exploratory runs are exported in `workloads/W2/all_weak` and `all_weakest` (scores only; `scripts/make_w2_weak.py` made them from the conversation texts, and `scripts/export_universe.py` wrote the exports).

The BARGAIN comparison (`bargain`, and its summary in `tables`) needs BARGAIN's released library at commit `3502b1a`, cloned from github.com/ucbepic/BARGAIN into `../external/BARGAIN-3502b1a` or pointed to by `BARGAIN_ROOT`, and the package tqdm, which the library imports (`pip install -e .[bargain]`). Without the library both are skipped and `results/bargain/` keeps the stored runs and summary.

To see what a rerun changed, use `git diff --stat`: `.gitattributes` makes Git compare text files without regard to line endings, which differ between the operating system that wrote the stored outputs (Windows) and yours. On Windows, `git status` can still list rebuilt files whose only change is their line endings; `git diff --stat` shows none of them, and `git add -A` clears them.

The steps one at a time: simulations (synthetic data, CPU only; 8 parallel jobs, about 30 minutes), then the tables:
```
bash scripts/paper_sim_tables.sh all     # or one target: simA, simAfine, simB, simC
python scripts/make_paper_tables.py
```
The targets write `results/table4_*` (simA), `results/table5_*` (simAfine), `results/table6_*` (simB) and `results/simC_*` (simC); the prefixes keep the table numbers of an earlier draft, and the old target names `table4`, `table5`, `table6` and `tableC` still work.

The split fraction f = 0.3 and the proposal margin ε = 0.02 were fixed before every reported run by a pilot with another seed. `scripts/pilot_f_eps.py` reruns that pilot with this package (16 settings of f and ε, setup A, 30 repetitions, a few minutes) and writes `results/pilot_f_eps/summary.md`.

Real workloads: build each universe from its export in `workloads/`, then replay it, for example
```
python scripts/build_universe.py workloads/W2/all/spec.json data/W2
python scripts/run_replay.py data/W2 --grid fine --R 400 --out results/W2_fine   # methods: see results/W2_fine_run.json
python scripts/make_w2_table.py
```
Add `--h8` to score violations against a second oracle run, if the cache has one. Add `--precision -1` for a recall-only target.

**Reproduction check (Nov 29–30, 2026).** `bash scripts/reproduce_all.sh all`, including the BARGAIN comparison, ran on a clean copy of the repository (no `data/`, no API keys). A machine shutdown interrupted it, and the remaining steps ran with the script's own commands and fewer shards, about 10 hours of wall-clock time in all on a 16 GB laptop (Intel Core 7 150U; Python 3.12.8, numpy 2.2.2, scipy 1.18.1). The 13 table and figure files the scripts write (`results/tables/` and `results/example/trace_table.tex`) came out byte-identical, and `sim/analytic.py` printed its stored log again. Of the 338 stored result files the run rewrote, 83 were byte-identical, 214 held the same numbers (they differ in timings, row or line order, or joined shard logs) and 41 differed in form (absolute paths, two columns the stored files lack, a number format, which method is named among tied worst cases) or, in one case, by 0.001 in a bootstrap bound of the BARGAIN comparison that the paper does not quote (it depended on row order, which is fixed since). Before the BARGAIN step the stored `results/bargain/bargain_pr_regions.csv` was deleted, because the script would otherwise have reused it (it now deletes it itself). Some replays can need more than 16 GB of memory at the default `JOBS=6`.

**Clean-environment check (Nov 30, 2026).** A copy of the repository in a virtual environment holding only the declared packages (numpy 2.2.2, scipy 1.18.1, scikit-learn 1.9.1; tqdm 4.70.1 for the BARGAIN step) passed the tests, and `tables` rewrote every table byte for byte. The script's own steps, rerun on part of the work (five real replays, setup B, the f/ε pilot, the g* check and 10 seeds of the BARGAIN step), reproduced every stored row.

## Cache format

A universe is a directory containing two files:
- `meta.json`: name, N, and per-predicate stage costs and oracle cost.
- `arrays.npz`: `oracle_j` of shape (N,), `scores_j` of shape (N, S_j), and optionally `oracle2_j` and `groups_j` (for a predicate that reads one side of a join pair: the id of the row it reads, so that `--labels rows` can charge one oracle call per distinct row).

Units are rows for filters and pairs for joins. Predicates are stored in execution order.

## Notes

- **The cost estimate does not affect validity.** PlanCert picks among certified candidates by cost estimated on the calibration sample. Any rule is valid there, because Theorem 4.4 only needs the candidate list to depend on split A alone.
- **`sim/` differs from this package in one detail.** The original scripts pick the cheapest plan using its *true* population cost, for both PlanCert and the B6 posterior baseline. This package uses estimated cost, as a deployed system must.
  - The synthetic data are identical: same seeds and the same draws. So the differences come only from the selection rule and from Monte Carlo noise. `results/tables/compare.md` lists every cell old → new.
  - On setup A with the coarse grid, every cost stays within 0.02 of the old value.
  - On the fine grid (200 repetitions), B6 violates δ = 0.1 at rates 0.195, 0.160 and 0.145 at n = 400, 800 and 1600. The original script gave 0.265, 0.175 and 0.130. B6 still exceeds δ.
  - Changes to `sim/` since the original commit `723f7b3` (`git diff 723f7b3 HEAD -- sim/` lists them): on Nov 27, 2026 the defaults of `sim/simA_pipeline.py` were set to the paper's f = 0.3 and ε = 0.02 (they were `FRAC = 0.5`, `MARGIN = 0.0`); the recall-only hindsight cost of setup B (0.0427), which `sim/simB_join.py` had written into the `oracle_fallback` column of `sim/results_simB.csv`, now has its own column, `hindsight_recall_only`, which `sim/make_tables.py` reads (no number changed); and two docstrings were updated.
- **No third-party data is redistributed.** `data/` is git-ignored. Each real workload is rebuilt from its original source by its own script, and `workloads/` holds only IDs, labels and scores.
- **Checking an amendment's hash.** `HYPOTHESES.md` records the SHA-256 of each dated amendment. Hash the committed file, for example `git show HEAD:amendments/2026-11-29_W6.md | sha256sum`; `.gitattributes` also keeps the files in `amendments/` byte-exact on checkout.

## API keys (for the real-model runs)

Copy `api_keys.example.txt` to `api_keys.txt` and put one `label = key` line per account. `api_keys.txt` is git-ignored: never commit it, and leave it out of any zip or Zenodo upload. `plancert/keypool.py` uses the keys from top to bottom. When an account runs out of credit, hits its spend limit or has its key rejected, the pool moves to the next key and logs only the label.

## Archived version

Each GitHub release of this repository is archived on Zenodo, which gives the snapshot a DOI. DOI of the submitted version: *added at the first release*. The archive's metadata is in `.zenodo.json` and the citation in `CITATION.cff`. The archive holds exactly the files of this repository: no `data/`, no API keys, and no conversation or review text.

## License

MIT. See `LICENSE`. This covers the code only; each dataset keeps its own license.

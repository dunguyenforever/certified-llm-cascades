# PlanCert: certified cascade plans

This repository holds the code for the paper *Certified Cascade Plans: Plan-Level Precision and Recall Guarantees for Semantic Filters and Joins* (PVLDB, under submission).

PlanCert chooses the thresholds of every cascade stage in a plan of semantic filters and joins. With probability at least 1 − δ over the calibration sample, the plan's result has recall ≥ τ_R and precision ≥ τ_P relative to the oracle plan.

## Layout

| Path | What it is |
|---|---|
| `plancert/universe.py` | Cached universe: oracle outputs, per-stage proxy scores, per-call costs. Save and load. |
| `plancert/plans.py` | Stage grids, cascade configurations, plan evaluation on samples and on the whole universe (§4.7), and the loss decomposition (Prop. 5.1). |
| `plancert/stats.py` | Signed-excess statistics (Prop. 4.1), sampling weights (§4.1), betting test (Thm. 4.2), and the Hoeffding and empirical-Bernstein ablations. Also a streaming test for anytime labeling (§4.6). |
| `plancert/select.py` | PlanCert (Alg. 1). Proposals on split A: grid frontier, or coordinate moves for large grids. Intersection-union certification on split B (Prop. 4.3). Union over candidates (Thm. 4.4) or fixed sequence (App. B). |
| `plancert/baselines.py` | B1 oracle, B2 fixed thresholds, B3 SUPG-style, B4 BARGAIN-style even split, B5 plug-in, B6 same-sample posterior, B7 grid Learn-then-Test. All are our constructions, not the original authors' code. |
| `plancert/replay.py` | Replay protocol (§7.6): common random numbers, Wilson intervals, paired bootstrap, H8 scoring against a second oracle run, and the hindsight optimum. |
| `scripts/build_universe.py` | Builds a universe cache from per-predicate CSVs of model outputs. |
| `scripts/make_synthetic.py` | Writes synthetic universes: §8 setups A and B, and a three-stage variant with a second oracle run. |
| `scripts/run_replay.py` | Runs every method on one universe and writes raw and summary CSVs. |
| `sim/` | The original simulation scripts and outputs behind Tables 4–6 of the paper. They are kept unchanged for provenance (see below). |
| `tests/` | Exact checks (App. A toy example, Prop. 4.1, Prop. 5.1, weights) and Monte Carlo validity checks (Thm. 4.2, Thm. 4.4, App. B). |

## Install and test

```
pip install -e .            # needs numpy and scipy
python tests/run_all.py     # or: pip install -e .[test] && pytest
```

The full suite runs in about 15 seconds.

## Reproduce

Synthetic setup A:
```
python scripts/make_synthetic.py setupA_indep data/synthA_indep
python scripts/run_replay.py data/synthA_indep --ns 400,800,1600 --R 400 --out results/synthA_indep_coarse
python scripts/run_replay.py data/synthA_indep --grid fine --ns 400,800,1600 --R 200 \
    --methods "B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert fixed-seq IUT" --out results/synthA_indep_fine
```

Real workloads, once the oracle pass and proxy pass are cached:
```
python scripts/build_universe.py workloads/W2/spec.json data/W2
python scripts/run_replay.py data/W2 --R 400 --out results/W2
```
Add `--h8` to score violations against a second oracle run, if the cache has one. Add `--precision -1` for a recall-only target.

Simulated Tables 4–6 of the paper (synthetic data, CPU only; 8 parallel jobs, about 30 minutes):
```
bash scripts/paper_sim_tables.sh all
python scripts/make_paper_tables.py     # writes results/tables/*.tex and compare.md (old sim/ vs package)
```

## Cache format

A universe is a directory containing two files:
- `meta.json`: name, N, and per-predicate stage costs and oracle cost.
- `arrays.npz`: `oracle_j` of shape (N,), `scores_j` of shape (N, S_j), and optionally `oracle2_j`.

Units are rows for filters and pairs for joins. Predicates are stored in execution order.

## Notes

- **The cost estimate does not affect validity.** PlanCert picks among certified candidates by cost estimated on the calibration sample. Any rule is valid there, because Theorem 4.4 only needs the candidate list to depend on split A alone.
- **`sim/` differs from this package in one detail.** The original scripts pick the cheapest plan using its *true* population cost, for both PlanCert and the B6 posterior baseline. This package uses estimated cost, as a deployed system must.
  - The synthetic data are identical: same seeds and the same draws. So the differences come only from the selection rule and from Monte Carlo noise. `results/tables/compare.md` lists every cell old → new.
  - On setup A with the coarse grid, every cost stays within 0.02 of the old value.
  - On the fine grid (200 repetitions), B6 violates δ = 0.1 at rates 0.195, 0.160 and 0.145 at n = 400, 800 and 1600. The original script gave 0.265, 0.175 and 0.130. B6 still exceeds δ.
- **No third-party data is redistributed.** `data/` is git-ignored. Each real workload is rebuilt from its original source by its own script.

## API keys (for the real-model runs)

Copy `api_keys.example.txt` to `api_keys.txt` and put one `label = key` line per account. `api_keys.txt` is git-ignored: never commit it, and leave it out of any zip or Zenodo upload. `plancert/keypool.py` uses the keys from top to bottom. When an account runs out of credit, hits its spend limit or has its key rejected, the pool moves to the next key and logs only the label.

## License

MIT. See `LICENSE`. This covers the code only; each dataset keeps its own license.

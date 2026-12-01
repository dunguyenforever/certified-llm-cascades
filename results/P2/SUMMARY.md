# P2 on W2: weaker proxies and τ ∈ {0.8, 0.95} (exploratory, post-freeze)

These runs were made on 2026-11-26, after HYPOTHESES.md was frozen (2026-11-24). They are not part of the frozen analysis plan and should be labelled exploratory.

The settings are the frozen W2 fine-grid ones: R = 400, n = 400/800/1600, δ = 0.1, f = 0.3, ε = 0.02, seed 20261105. Only the main methods were run; the ablations were left out. The oracle is always the cached Opus labels.

Weaker proxies come from `scripts/make_w2_weak.py`. Both use all-MiniLM-L6-v2 embeddings, are rescaled by rank, and are charged Haiku's stage cost (0.0234).
- **weak:** logistic regression fit on the 300 pilot units' Opus labels. AUC measured off the pilot units is 0.62 for personal_attack and 0.79 for content_dispute (0.795; corrected Nov 30 from 0.80).
- **weakest:** zero-shot cosine similarity to the predicate question. AUC is 0.62 and 0.52.
- **Haiku, for reference:** AUC 0.97 and 0.93.

Rerun:
```
python scripts/make_w2_weak.py
python scripts/run_replay.py data/W2 --grid fine --ns 400,800,1600 --R 400 --K 8,16 --recall 0.8 --precision 0.8 \
  --methods "B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16" \
  --out results/P2/W2_t80_fine       # likewise 0.95 -> W2_t95_fine; data/W2_weak, data/W2_weakest at 0.9
```

## Violation rate (Wilson 95% upper bound) and total cost / B1, at n = 400 / 800 / 1600

| Setting | Hindsight exec | PlanCert K=8 viol | PlanCert K=8 cost | B4 cost | B7 cost | B6 viol | B2 viol |
|---|---|---|---|---|---|---|---|
| Haiku, τ = 0.9 (frozen main run) | 0.14 | 0 / 0 / 0 | 0.84 / 0.56 / 0.71 | 1.12 / 1.20 / 0.88 | 1.12 / 0.55 / 0.71 | 0.068 / 0.115 / 0.105 | 0 |
| Haiku, τ = 0.8 | 0.07 | 0 / 0 / 0 | 0.32 / 0.39 / 0.63 | 1.04 / 0.54 / 0.70 | 0.31 / 0.39 / 0.62 | 0.043 / 0.025 / 0.022 | 0 |
| Haiku, τ = 0.95 | 0.22 | 0 / 0 / 0 | 1.12 / 1.04 / 0.89 | 1.12 / 1.25 / 1.46 | 1.12 / 1.25 / 0.91 | **0.175 / 0.142 / 0.145** | 0 |
| weak proxy, τ = 0.9 | 0.67 | 0 / 0 / 0 | 1.06 / 1.09 / 1.28 | 1.12 / 1.24 / 1.44 | 1.12 / 1.11 / 1.28 | **0.117** / 0.098 / 0.070 | **1.00** |
| weakest proxy, τ = 0.9 | 0.82 | 0 / 0.003 / 0 | 1.11 / 1.20 / 1.41 | 1.12 / 1.25 / 1.49 | 1.12 / 1.22 / 1.42 | **0.168 / 0.198 / 0.165** | **1.00** |

Every PlanCert Wilson upper bound is ≤ 0.014. Oracle-fallback rates for PlanCert K=8:
- τ = 0.8: 0.03 / 0 / 0
- τ = 0.95: 1.00 / 0.62 / 0.04
- weak: 0.50 / 0.04 / 0
- weakest: 0.60 / 0.09 / 0

Full numbers are in `*_summary.csv`.

## Reading
- **Validity holds.** PlanCert never exceeds δ in any new cell. The worst is 0.003 (weakest proxy, n = 800), so the frozen H1 rule (≤ 0.130) holds in all 12 new cells.
- **The heuristic baselines break.**
  - B6 exceeds δ at τ = 0.95 in all three n, with point estimates 0.14–0.18. It also exceeds δ in all three n with the weakest proxy, and at n = 400 with the weak one. On the frozen run, B6 exceeded δ only at n = 800 and 1600.
  - B2 (fixed thresholds) violates in 100% of repetitions with either weaker proxy. This is the real-data version of simC's "fragile default".
- **Savings depend on proxy strength and τ.**
  - At τ = 0.8, PlanCert costs 0.32–0.63 and matches B7. It beats B4 by about 0.7 at n = 400.
  - At τ = 0.95, PlanCert needs n = 1600 to stop falling back, reaching 0.89. That is still below B4's 1.46.
  - With weaker proxies, even the hindsight-best plan executes at 0.67–0.82 of the oracle plan. Adding the label cost, every certified method costs more than B1 (always oracle). PlanCert's cost stays at or below B4's and B7's in every cell, but certification does not pay here. This is the break-even the paper already describes.

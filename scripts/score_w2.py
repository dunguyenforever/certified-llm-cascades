"""Score the frozen hypotheses H1 to H4 on W2 (HYPOTHESES.md section 3) from the replay CSVs.

    python scripts/score_w2.py            -> results/W2_hypotheses.txt (also printed)

Reads results/W2_fine_{summary,raw}.csv and results/W2_coarse_{summary,raw}.csv.
H1: every PlanCert cell (both grids) has violation rate <= delta + 2 SE = 0.130.
H2: B6 violates above delta = 0.1 (point estimate) in some cell (here the W2 cells; W4 is in score_w4.py).
H3: on the fine grid, PlanCert frontier K=8 saves at least 10% over B4 at every n; the saving is the paired mean of
    1 - cost(PlanCert) / cost(B4) over repetitions.
H4: (a) fine grid, n = 400: PlanCert K=8 has lower mean total cost than B7; (b) coarse grid, n = 1600: B7 costs at
    most PlanCert K=8 + 0.01.
Intervals: percentile bootstrap over repetitions, 10^4 resamples, seed 20261105 (the replay seed). The first version
of this file was written by an inline script that is not in the repository; this script reproduces every number in
it except the lower end of the H3 interval at n = 400 (22.2 here, 22.1 there), from a different bootstrap draw.
"""
import csv
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from plancert.replay import paired_bootstrap  # noqa: E402

RES = os.path.join(ROOT, "results")
PC, B4, B6, B7 = "PlanCert frontier K=8", "B4 even split", "B6 posterior", "B7 grid LTT"
DELTA, B, SEED = 0.1, 10_000, 20261105


def load(grid, part):
    return list(csv.DictReader(open(os.path.join(RES, f"W2_{grid}_{part}.csv"), encoding="utf8")))


def costs(raw, method, n):
    rows = sorted((r for r in raw if r["method"] == method and int(r["n_cal"]) == n), key=lambda r: int(r["rep"]))
    return np.array([float(r["cost_ratio"]) for r in rows])


def main():
    summ = {g: load(g, "summary") for g in ("fine", "coarse")}
    raw = {g: load(g, "raw") for g in ("fine", "coarse")}
    R = int(summ["fine"][0]["runs"])
    bound = DELTA + 2 * math.sqrt(DELTA * (1 - DELTA) / R)
    ns = sorted({int(r["n_cal"]) for r in summ["fine"]})
    L = []

    cells = [(float(r["violation_rate"]), g, int(r["n_cal"]), r["method"])
             for g in summ for r in summ[g] if r["method"].startswith("PlanCert")]
    worst = max(cells)
    L.append(f"H1: PlanCert violation rate <= {bound:.3f} in every cell")
    L.append(f"  worst PlanCert cell: {worst[0]:.4f} ({worst[1]}, n={worst[2]}, {worst[3]}) -> "
             + ("PASS" if worst[0] <= bound else "FAIL"))

    L.append(f"H2: B6 violation > {DELTA:.2f} in some cell")
    b6 = [(g, r) for g in summ for r in summ[g] if r["method"] == B6]
    for g, r in b6:
        L.append(f"  {g} n={r['n_cal']}: {float(r['violation_rate']):.4f} "
                 f"[{float(r['wilson_lo']):.3f}, {float(r['wilson_hi']):.3f}]")
    L.append("  -> " + ("PASS" if any(float(r["violation_rate"]) > DELTA for _, r in b6) else "FAIL") + " on W2")

    L.append("H3: PlanCert K=8 saves >=10% vs B4 at every n (fine); paired-mean saving [95% bootstrap interval]")
    for n in ns:
        pc, b4 = costs(raw["fine"], PC, n), costs(raw["fine"], B4, n)
        s = 1 - pc / b4
        idx = np.random.default_rng(SEED).integers(0, len(s), (B, len(s)))
        lo, hi = np.quantile(s[idx].mean(1), [0.025, 0.975])
        L.append(f"  n={n}: {100 * s.mean():.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] "
                 + ("PASS" if s.mean() >= 0.10 else "FAIL") + ("; interval excludes 0" if lo > 0 else ""))

    d, lo, hi = paired_bootstrap(costs(raw["fine"], PC, 400), costs(raw["fine"], B7, 400), B=B, seed=SEED)
    L.append("H4a: fine, n=400: PlanCert K=8 mean cost < B7")
    L.append(f"  PlanCert - B7 = {d:.4f} [{lo:.4f}, {hi:.4f}] " + ("PASS" if d < 0 else "FAIL"))
    d, lo, hi = paired_bootstrap(costs(raw["coarse"], B7, 1600), costs(raw["coarse"], PC, 1600), B=B, seed=SEED)
    L.append("H4b: coarse, n=1600: B7 <= PlanCert K=8 + 0.01")
    L.append(f"  B7 - PlanCert = {d:.4f} [{lo:.4f}, {hi:.4f}] " + ("PASS" if d <= 0.01 else "FAIL"))

    L += ["", "Mean total cost / oracle plan (fine | coarse)"]
    get = {g: {(r["method"], int(r["n_cal"])): r for r in summ[g]} for g in summ}
    for n in ns:
        for r in summ["fine"]:
            if int(r["n_cal"]) == n:
                c = get["coarse"].get((r["method"], n))
                L.append(f"  n={n:5d} {r['method']:32s} {float(r['mean_cost_ratio']):.3f} | "
                         + (f"{float(c['mean_cost_ratio']):.3f}" if c else "--"))
    text = "\n".join(L)
    open(os.path.join(RES, "W2_hypotheses.txt"), "w", encoding="utf8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

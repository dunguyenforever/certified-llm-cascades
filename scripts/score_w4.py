"""Score the frozen hypotheses on W4 (HYPOTHESES.md §3 and the §6 amendment) from the replay CSVs.

    python scripts/score_w4.py            -> results/W4_hypotheses.txt (also printed)

H1: every PlanCert cell has violation rate <= delta + 2 SE = 0.130.
H2: B6 violates above delta = 0.1 in some cell (W2 or W4; here the W4 cells).
H6: at the largest n where PlanCert frontier K=8 certifies (no oracle fallback) in at least half the repetitions,
    calibration labels are more than 25% of its total cost; and at every n with n > (1 - rho)N its mean total cost
    is >= 1, where rho is the oracle fraction of the delivered plan (exec cost / N here: one predicate, oracle cost 1,
    proxy cost 0).
"""
import csv
import json
import math
import os
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
BASE = os.path.join(RES, "W4_join")
HEAD = "PlanCert frontier K=8"


def main():
    summ = list(csv.DictReader(open(BASE + "_summary.csv", encoding="utf8")))
    raw = list(csv.DictReader(open(BASE + "_raw.csv", encoding="utf8")))
    run = json.load(open(BASE + "_run.json"))
    N = int(round(run["oracle_plan_cost"]))
    R = int(summ[0]["runs"])
    delta = 0.1
    bound = delta + 2 * math.sqrt(delta * (1 - delta) / R)
    ns = sorted({int(r["n_cal"]) for r in summ})
    L = [f"W4 Rotten Tomatoes reviews join: N = {N}, R = {R}, grid = {run['grid_size']} plans, "
         f"hindsight best execution cost = {run['hindsight_exec_cost_ratio']:.3f}"]

    pc = [r for r in summ if r["method"].startswith("PlanCert")]
    worst = max(pc, key=lambda r: float(r["violation_rate"]))
    L.append(f"H1: PlanCert violation rate <= {bound:.3f} in every cell")
    L.append(f"  worst PlanCert cell: {float(worst['violation_rate']):.4f} (n={worst['n_cal']}, {worst['method']}) -> "
             + ("PASS" if float(worst["violation_rate"]) <= bound else "FAIL"))

    L.append("H2: B6 violation > 0.10 in some cell")
    b6 = [r for r in summ if r["method"] == "B6 posterior"]
    for r in b6:
        L.append(f"  n={r['n_cal']}: {float(r['violation_rate']):.4f} [{float(r['wilson_lo']):.3f}, {float(r['wilson_hi']):.3f}]")
    L.append("  -> " + ("PASS" if any(float(r["violation_rate"]) > delta for r in b6) else "FAIL") + " on W4")

    by = defaultdict(list)
    for r in raw:
        if r["method"] == HEAD:
            by[int(r["n_cal"])].append(r)
    L.append(f"H6: labels > 25% of {HEAD} total cost at the largest n certifying in >= half the runs; "
             f"total cost >= 1 at every n > (1 - rho)N")
    cert = [n for n in ns if sum(int(r["fallback"]) for r in by[n]) <= len(by[n]) / 2]
    for n in ns:
        rows = by[n]
        lab = sum(float(r["label_cost"]) for r in rows) / len(rows)
        ex = sum(float(r["exec_cost"]) for r in rows) / len(rows)
        fb = sum(int(r["fallback"]) for r in rows) / len(rows)
        L.append(f"  n={n:6d}: fallback {fb:.3f}; mean exec {ex / N:.3f} + labels {lab / N:.3f} = {(ex + lab) / N:.3f} "
                 f"of the oracle plan; label share {lab / (ex + lab):.1%}; rho = {ex / N:.3f}, (1 - rho)N = {(1 - ex / N) * N:.0f}")
    if cert:
        n = max(cert)
        rows = by[n]
        share = sum(float(r["label_cost"]) for r in rows) / sum(float(r["exec_cost"]) + float(r["label_cost"]) for r in rows)
        L.append(f"  (a) largest certifying n = {n}: label share {share:.1%} -> " + ("PASS" if share > 0.25 else "FAIL"))
    else:
        L.append("  (a) PlanCert certifies in fewer than half the runs at every n -> not testable")
    big = []
    for n in ns:
        rows = by[n]
        rho = sum(float(r["exec_cost"]) for r in rows) / len(rows) / N
        if n > (1 - rho) * N:
            big.append((n, sum(float(r["cost_ratio"]) for r in rows) / len(rows)))
    if big:
        L.append("  (b) " + "; ".join(f"n={n}: mean total {c:.3f}" for n, c in big) + " -> "
                 + ("PASS" if all(c >= 1 for _, c in big) else "FAIL"))
    else:
        L.append("  (b) no n in the frozen grid exceeds (1 - rho)N -> holds vacuously (not informative)")

    L.append("")
    L.append("Mean total cost / oracle plan, violation rate, fallback rate")
    for n in ns:
        for r in summ:
            if int(r["n_cal"]) == n:
                L.append(f"  n={n:6d} {r['method']:34s} cost {float(r['mean_cost_ratio']):.3f}  viol {float(r['violation_rate']):.4f}"
                         f"  fallback {float(r['oracle_fallback']):.3f}")
    text = "\n".join(L)
    open(os.path.join(RES, "W4_hypotheses.txt"), "w", encoding="utf8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

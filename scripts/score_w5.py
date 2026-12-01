"""Score the W5 hypotheses (amendments/2026-11-27_W5.md) from the replay CSVs and the W5 export.

    python scripts/score_w5.py            -> results/W5/hypotheses.txt (also printed)

H10 (a): every PlanCert method (K=8, K=16, fixed-seq) violates at a rate <= delta + 2 SE = 0.130 at every n.
H10 (b): PlanCert K=8's mean total cost is below 1 (B1) at at least one n.
H10 (c): PlanCert K=8's mean total cost is below B4's at at least one n and at most B4's + 0.01 at every n; paired mean
         saving (B4 - PlanCert) / B4 with a 95% paired-bootstrap CI (10,000 resamples).
H10 (d): at the largest n where PlanCert K=8 certifies in at least half the repetitions, labels are > 25% of its
         total cost. The break-even n is reported.
All costs are in W4 Opus-call units and divided by B1. The universe is read from data/W5 (built from
workloads/W5/all if missing).
"""
import csv
import json
import math
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from plancert import PlanSpace, Universe  # noqa: E402
from plancert.replay import paired_bootstrap  # noqa: E402
from run_replay import GRIDS  # noqa: E402

RES = os.path.join(ROOT, "results", "W5")
BASE = os.path.join(RES, "W5_filter_join")
WL = os.path.join(ROOT, "workloads", "W5", "all")
DATA = os.path.join(ROOT, "data", "W5")
HEAD = "PlanCert frontier K=8"
PC = ["PlanCert frontier K=8", "PlanCert frontier K=16", "PlanCert fixed-seq IUT"]


def auc(y, s):
    """Mann-Whitney AUC with ties counted as one half."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); sv = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    P, Nn = y.sum(), (~y).sum()
    return float((ranks[y].sum() - P * (P + 1) / 2) / (P * Nn))


def load_universe():
    if not os.path.exists(os.path.join(DATA, "meta.json")):
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "build_universe.py"), os.path.join(WL, "spec.json"),
                        DATA], check=True, stdout=subprocess.DEVNULL)
    return Universe.load(DATA)


def main():
    summ = list(csv.DictReader(open(BASE + "_summary.csv", encoding="utf8")))
    raw = list(csv.DictReader(open(BASE + "_raw.csv", encoding="utf8")))
    run = json.load(open(BASE + "_run.json", encoding="utf8"))
    spec = json.load(open(os.path.join(WL, "spec.json"), encoding="utf8"))
    c_o = spec["notes"]["filter_cost_per_review"]["oracle"]
    c_h = spec["notes"]["filter_cost_per_review"]["proxy"]
    U = load_universe()
    B1 = U.oracle_plan_cost()
    assert abs(B1 - run["oracle_plan_cost"]) < 1e-6
    R = int(summ[0]["runs"])
    delta = 0.1
    bound = delta + 2 * math.sqrt(delta * (1 - delta) / R)
    ns = sorted({int(r["n_cal"]) for r in summ})
    get = {(r["method"], int(r["n_cal"])): r for r in summ}
    by = defaultdict(list)
    for r in raw:
        by[(r["method"], int(r["n_cal"]))].append(r)
    for v in by.values():
        v.sort(key=lambda r: int(r["rep"]))

    f = [r for r in csv.DictReader(open(os.path.join(WL, "mentions_acting.csv"), encoding="utf8"))]
    fy = np.array([int(r["oracle"]) for r in f]); fs = np.array([float(r["proxy_haiku"]) for r in f])
    fp, jp = U.predicates
    kept_pairs = int(fp.oracle.sum())
    L = [f"W5 Rotten Tomatoes filter then join: N = {U.N} pairs (300 x 300), R = {R}, grid = {run['grid_size']} plans "
         f"(filter `three` x join `join`), labels = rows",
         f"  filter mentions_acting (left review): Opus yes on {fy.sum()} of {len(fy)} reviews ({fy.mean():.3f}); "
         f"Haiku AUC vs Opus {auc(fy, fs):.3f}",
         f"  join same_movie_same_verdict: Opus yes on {int(jp.oracle.sum())} of {U.N} pairs ({jp.oracle.mean():.4f})",
         f"  |Y*| = {int(U.y_star().sum())} pairs ({U.y_star().mean():.4f})",
         f"  costs (unit = one W4 Opus join call): filter per review Opus c_O = {c_o:.4f}, Haiku c_H = {c_h:.5f}; "
         f"join oracle 1, embedding 0",
         f"  B1 = {B1:.2f} = filter {300 * c_o:.2f} (300 Opus calls) + join {kept_pairs} (pairs whose left review "
         f"Opus accepts); hindsight best execution cost = {run['hindsight_exec_cost_ratio']:.4f} of B1", ""]

    L.append(f"H10 (a): every PlanCert method violates at a rate <= {bound:.3f} at every n")
    worst = max((get[(m, n)] for m in PC for n in ns), key=lambda r: float(r["violation_rate"]))
    for m in PC:
        L.append(f"  {m:24s} " + "  ".join(f"n={n}: {float(get[(m, n)]['violation_rate']):.4f}" for n in ns))
    ok_a = float(worst["violation_rate"]) <= bound
    L.append(f"  worst: {float(worst['violation_rate']):.4f} ({worst['method']}, n={worst['n_cal']}) -> "
             + ("PASS" if ok_a else "FAIL"))

    pc = {n: float(get[(HEAD, n)]["mean_cost_ratio"]) for n in ns}
    L.append(f"H10 (b): {HEAD} mean total cost < 1 at some n")
    L.append("  " + "; ".join(f"n={n}: {pc[n]:.4f}" for n in ns) + " -> "
             + ("PASS" if any(v < 1 for v in pc.values()) else "FAIL"))

    L.append(f"H10 (c): {HEAD} below B4 at some n and <= B4 + 0.01 at every n")
    b4 = {n: float(get[("B4 even split", n)]["mean_cost_ratio"]) for n in ns}
    for n in ns:
        a = np.array([float(r["cost_ratio"]) for r in by[("B4 even split", n)]])
        b = np.array([float(r["cost_ratio"]) for r in by[(HEAD, n)]])
        assert [r["rep"] for r in by[("B4 even split", n)]] == [r["rep"] for r in by[(HEAD, n)]]
        rel = (a - b) / a
        m, lo, hi = paired_bootstrap(rel, np.zeros_like(rel), B=10_000, seed=0)
        L.append(f"  n={n:6d}: B4 {b4[n]:.4f}, PlanCert {pc[n]:.4f}; saving (B4 - PC)/B4 = {m:.1%} "
                 f"[{lo:.1%}, {hi:.1%}]")
    ok_c = any(pc[n] < b4[n] for n in ns) and all(pc[n] <= b4[n] + 0.01 for n in ns)
    L.append("  -> " + ("PASS" if ok_c else "FAIL"))

    # cost split of the delivered plans (needs the `plan` column, run_replay.py --log-plans)
    gn = run["args"]["grid"].split(",")
    space = PlanSpace(U, [[GRIDS[g]() for _ in range(p.n_stages)] for p, g in zip(U.predicates, gn)])
    allu = np.arange(U.N)
    split_cache = {}

    def split(plan_s):
        if plan_s not in split_cache:
            c0, c1 = (int(v) for v in plan_s.split("-"))
            e0 = space.eval_predicate(0, [c0], allu)
            e1 = space.eval_predicate(1, [c1], allu)
            split_cache[plan_s] = (float(e0.cost[0].sum()), float((e1.cost[0] * e0.passed[0]).sum()))
        return split_cache[plan_s]

    has_plan = "plan" in raw[0]
    L.append(f"H10 (d): label share of {HEAD} total cost > 25% at the largest n certifying in >= half the runs")
    L.append(f"  split of the mean total cost (fractions of B1){'' if has_plan else ' (no plan column: exec only)'}")
    cert = []
    for n in ns:
        rows = by[(HEAD, n)]
        lab = np.mean([float(r["label_cost"]) for r in rows])
        ex = np.mean([float(r["exec_cost"]) for r in rows])
        fb = np.mean([int(r["fallback"]) for r in rows])
        rows_lab = np.mean([(float(r["label_cost"]) - n) / c_o for r in rows])
        if fb <= 0.5:
            cert.append(n)
        s = ""
        if has_plan:
            fe = np.mean([split(r["plan"])[0] for r in rows]); je = np.mean([split(r["plan"])[1] for r in rows])
            assert abs(fe + je - ex) < 1e-6 * max(1.0, ex)
            s = f"filter exec {fe / B1:.4f} + join exec {je / B1:.4f} + "
        L.append(f"  n={n:6d}: fallback {fb:.3f}; {s}labels {lab / B1:.4f} (join {n / B1:.4f}, filter "
                 f"{(lab - n) / B1:.4f} = {rows_lab:.1f} distinct left reviews) = {(ex + lab) / B1:.4f}; "
                 f"label share {lab / (ex + lab):.1%}")
    if cert:
        n = max(cert)
        rows = by[(HEAD, n)]
        share = sum(float(r["label_cost"]) for r in rows) / sum(float(r["exec_cost"]) + float(r["label_cost"])
                                                                for r in rows)
        L.append(f"  largest certifying n = {n}: label share {share:.1%} -> " + ("PASS" if share > 0.25 else "FAIL"))
        ex = np.mean([float(r["exec_cost"]) for r in rows])
        # break-even: n + c_O * E[distinct left reviews among n draws] = B1 - exec
        lab_of = lambda m: m + c_o * 300 * (1 - (1 - 1 / 300) ** m)
        lo_, hi_ = 0.0, 10 * B1
        for _ in range(200):
            mid = (lo_ + hi_) / 2
            lo_, hi_ = (mid, hi_) if lab_of(mid) < B1 - ex else (lo_, mid)
        L.append(f"  break-even n (labels alone = B1 - PlanCert's mean execution cost at n={n}): about {lo_:,.0f} "
                 f"pairs ({lo_ / U.N:.1%} of N)")
    else:
        L.append("  PlanCert certifies in fewer than half the runs at every n -> not testable")

    L.append("")
    L.append("Paired differences of mean total cost / B1 (outside the hypotheses), mean [95% bootstrap CI, 10,000 resamples]")
    pairs = [("PlanCert frontier K=8", "B7 grid LTT"), ("PlanCert fixed-seq IUT", "PlanCert frontier K=8"),
             ("PlanCert fixed-seq IUT", "B7 grid LTT"), ("PlanCert fixed-seq IUT", "B1 oracle")]
    for a_, b_ in pairs:
        for n in ns:
            a = np.array([float(r["cost_ratio"]) for r in by[(a_, n)]])
            b = np.array([float(r["cost_ratio"]) for r in by[(b_, n)]])
            m, lo, hi = paired_bootstrap(a, b, B=10_000, seed=0)
            L.append(f"  n={n:6d} {a_} - {b_}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    L.append("")
    L.append("Mean execution cost / B1 (labels excluded)")
    for m in dict.fromkeys(r["method"] for r in summ):
        L.append(f"  {m:24s} " + "  ".join(
            f"n={n}: {np.mean([float(r['exec_cost']) for r in by[(m, n)]]) / B1:.4f}" for n in ns))
    L.append("")
    L.append("Mean total cost / B1, violation rate [Wilson 95%], fallback rate")
    for n in ns:
        for r in summ:
            if int(r["n_cal"]) == n:
                L.append(f"  n={n:6d} {r['method']:24s} cost {float(r['mean_cost_ratio']):.4f}  viol "
                         f"{float(r['violation_rate']):.4f} [{float(r['wilson_lo']):.3f}, {float(r['wilson_hi']):.3f}]"
                         f"  fallback {float(r['oracle_fallback']):.3f}")
    text = "\n".join(L)
    os.makedirs(RES, exist_ok=True)
    open(os.path.join(RES, "hypotheses.txt"), "w", encoding="utf8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

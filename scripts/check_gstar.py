"""Monte Carlo check of Eq. (eq:gstar), the leading-term certification margin
    g*(n_B) = sqrt(2 tau (1 - tau) ln(K / delta) / (n_B pi)),
against the betting test actually used by PlanCert (plancert.stats.betting_reject). Two checks:

  1. Power. A plan with true recall tau + g is tested on n_B uniform draws at level delta / K. For each g, the
     rejection rate over R repetitions; report the g at which the test rejects in 50% and 80% of repetitions,
     next to g*.
  2. Margins in the stored runs. For PlanCert frontier K=8 in the simulated tables (results/table4_*, table5,
     table6_*) and the W2 replay, the median recall and precision margins (true value minus target) of the plans
     that were certified (fallback runs excluded), next to g* for recall and the analogous g* for precision
     (tau_P and the density of Yhat in place of tau_R and pi).

    python scripts/check_gstar.py            -> results/gstar_check.md (and .csv for the power curve)

No number in the output is typed by hand. Seed 20261105.
"""
import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from plancert.stats import betting_reject  # noqa: E402
from plancert.universe import Universe  # noqa: E402

TAU, DELTA, K, F, R = 0.9, 0.1, 8, 0.3, 1000
SEED = 20261105


def gstar(tau, pi, n_b, k=K, delta=DELTA):
    return math.sqrt(2 * tau * (1 - tau) * math.log(k / delta) / (n_b * pi))


def power(pi, n_b, g, rng, reps=R, tau=TAU):
    """Rejection rate of the recall test for a plan with true recall tau + g (uniform sampling)."""
    hits, chunk = 0, 200  # chunks keep the (n_B, reps) matrix small at n_B = 56,000
    for s in range(0, reps, chunk):
        m = min(chunk, reps - s)
        y = rng.random((n_b, m)) < pi
        kept = rng.random((n_b, m)) < tau + g
        hits += int(betting_reject(y * (kept - tau), -tau, DELTA / K).sum())
    return hits / reps


def crossing(gs, pw, level):
    """Linear interpolation of the smallest g with power >= level."""
    for i in range(1, len(gs)):
        if pw[i - 1] < level <= pw[i]:
            return gs[i - 1] + (level - pw[i - 1]) * (gs[i] - gs[i - 1]) / (pw[i] - pw[i - 1])
    return float("nan")


def load_csv(name):
    p = os.path.join(ROOT, "results", name)
    return list(csv.DictReader(open(p, encoding="utf8"))) if os.path.exists(p) else []


def main():
    rng = np.random.default_rng(SEED)
    out = ["# Monte Carlo check of Eq. (gstar)", "",
           f"tau = {TAU}, delta = {DELTA}, K = {K}, test level delta/K, betting test of plancert.stats, "
           f"{R} repetitions per point, seed {SEED}. n_B = (1 - f) n with f = {F}.", "",
           "## 1. Power of the recall test at true recall tau + g", "",
           "| setting | pi | n_B | g* | g at 50% power | g at 80% power | ratio g50 / g* | ratio g80 / g* |",
           "|---|---|---|---|---|---|---|---|"]
    curve = []
    settings = [("setup A, n=800", 0.2536, 560), ("setup A, n=1600", 0.2536, 1120),
                ("setup B, n=2e4", 0.005, 14000), ("setup B, n=8e4", 0.005, 56000)]
    for name, pi, n_b in settings:
        gs_ = gstar(TAU, pi, n_b)
        gs = [x for x in np.round(np.linspace(0.0, min(2.2 * gs_, 1 - TAU - 1e-3), 12), 4)]
        pw = []
        for g in gs:
            p = power(pi, n_b, g, rng)
            pw.append(p)
            curve.append(dict(setting=name, pi=pi, n_B=n_b, g=g, g_over_gstar=round(g / gs_, 3), power=p))
            print(f"{name}: g={g:.4f} power={p:.3f}", flush=True)
        g50, g80 = crossing(gs, pw, 0.5), crossing(gs, pw, 0.8)
        out.append(f"| {name} | {pi} | {n_b} | {gs_:.3f} | {g50:.3f} | {g80:.3f} | {g50 / gs_:.2f} | {g80 / gs_:.2f} |")
    with open(os.path.join(ROOT, "results", "gstar_power.csv"), "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve[0])); w.writeheader(); w.writerows(curve)

    out += ["", "## 2. Margins of the certified plans in the stored runs (PlanCert frontier K=8, fallback runs excluded)", "",
            "Recall margin = true recall - tau_R; precision margin = true precision - tau_P. g*_P uses tau_P and the "
            "density of Yhat, estimated as pi * median recall / median precision.", "",
            "| run | n | certified runs | median recall margin | g*_R | median precision margin | g*_P | "
            "median min(margin / g*) |", "|---|---|---|---|---|---|---|---|"]
    w2 = Universe.load(os.path.join(ROOT, "data", "W2")).y_star().mean()
    runs = [("table4_indep", 0.2536, 0.9), ("table4_corr", None, 0.9), ("table5", 0.2536, 0.9),
            ("table6_p90_uniform", 0.005, 0.9), ("table6_none_uniform", 0.005, None), ("W2_fine", float(w2), 0.9)]
    for tag, pi, tp in runs:
        rows = [r for r in load_csv(tag + "_raw.csv") if r["method"] == "PlanCert frontier K=8"]
        if not rows:
            continue
        if pi is None:  # read the positive rate of the synthetic universe from its run file
            uni = json.load(open(os.path.join(ROOT, "results", tag + "_run.json")))["args"]["universe"]
            pi = float(Universe.load(os.path.join(ROOT, uni)).y_star().mean())
        for n in sorted({int(r["n_cal"]) for r in rows}):
            cert = [r for r in rows if int(r["n_cal"]) == n and r["fallback"] == "0"]
            if not cert:
                out.append(f"| {tag} | {n} | 0 | | | | | |")
                continue
            n_b = (1 - F) * n
            rec = np.array([float(r["recall"]) for r in cert])
            prec = np.array([float(r["precision"]) for r in cert])
            gR = gstar(TAU, pi, n_b)
            mR = rec - TAU
            if tp is None:
                ratio, pcell, gpcell = mR / gR, "", ""
            else:
                dens = pi * np.median(rec) / np.median(prec)
                gP = gstar(tp, dens, n_b)
                mP = prec - tp
                ratio = np.minimum(mR / gR, mP / gP)
                pcell, gpcell = f"{np.median(mP):.3f}", f"{gP:.3f}"
            out.append(f"| {tag} | {n} | {len(cert)} | {np.median(mR):.3f} | {gR:.3f} | {pcell} | {gpcell} | "
                       f"{np.median(ratio):.2f} |")
    txt = "\n".join(out) + "\n"
    open(os.path.join(ROOT, "results", "gstar_check.md"), "w", encoding="utf8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()

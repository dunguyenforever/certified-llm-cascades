"""Pilot for the split fraction f and the proposal margin eps, rerun with the plancert package.

    python -I scripts/pilot_f_eps.py        -> results/pilot_f_eps/*_summary.csv and results/pilot_f_eps/summary.md

Every run in the paper uses f = 0.3 and eps = 0.02 (the defaults of plancert.select.plancert), on the simulations and
on the real workloads alike. They were fixed before the reported runs by a pilot of 20 to 30 repetitions with another
seed, made with the original prototype (sim/simA_pipeline.py). This script reruns that pilot with the package, so it
needs no other code: setup A of Section 8 (indep and corr, coarse grid, 2304 plans), new universe realizations and
draws (seed 20261127, +1000 for corr), 30 repetitions, n = 400, 800, 1600, PlanCert frontier K = 8, and 16 settings
f in {0.2, 0.3, 0.4, 0.5} x eps in {0, 0.01, 0.02, 0.04}. Total cost is execution plus labels, as a fraction of the
always-oracle cost, averaged over the three n and then over the two scenarios.
"""
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "pilot_f_eps")
PY = [sys.executable, "-I"]
SCEN = {"indep": ("setupA_indep", 20261127), "corr": ("setupA_corr", 20262127)}
FS = [0.2, 0.3, 0.4, 0.5]
EPS = [0.0, 0.01, 0.02, 0.04]
NS = "400,800,1600"
R = 30
METHOD = "PlanCert frontier K=8"
PAPER = (0.3, 0.02)


def tag(f, e):
    return f"f{f:.2f}_e{e:.2f}"


def make_universes():
    # The scripts run from ROOT with paths relative to it, so logs and *_run.json files hold no absolute path.
    for name, (kind, seed) in SCEN.items():
        d = f"data/synthA_pilot_{name}"
        if not os.path.exists(os.path.join(ROOT, d, "meta.json")):
            subprocess.run(PY + ["scripts/make_synthetic.py", kind, d, "--seed", str(seed)], cwd=ROOT, check=True)


def run_one(job):
    name, f, e = job
    seed = SCEN[name][1]
    out = os.path.join(OUT, f"{name}_{tag(f, e)}")
    if os.path.exists(out + "_summary.csv"):
        return out
    with open(out + ".log", "w", encoding="utf8") as log:
        subprocess.run(PY + ["scripts/run_replay.py", f"data/synthA_pilot_{name}", "--ns", NS, "--R", str(R),
                             "--seed", str(seed), "--f", str(f), "--eps", str(e), "--K", "8",
                             "--methods", METHOD, "--out", f"results/pilot_f_eps/{name}_{tag(f, e)}"],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return out


def summarize():
    rows = []
    for f in FS:
        for e in EPS:
            per = {}
            vmax = 0.0
            for name in SCEN:
                s = list(csv.DictReader(open(os.path.join(OUT, f"{name}_{tag(f, e)}_summary.csv"), encoding="utf8")))
                s = [r for r in s if r["method"] == METHOD]
                per[name] = sum(float(r["mean_cost_ratio"]) for r in s) / len(s)
                vmax = max(vmax, max(float(r["violation_rate"]) for r in s))
            rows.append(dict(f=f, eps=e, indep=per["indep"], corr=per["corr"],
                             mean=(per["indep"] + per["corr"]) / 2, vmax=vmax))
    rows.sort(key=lambda r: r["mean"])
    best = rows[0]
    paper = next(r for r in rows if (r["f"], r["eps"]) == PAPER)
    rank = rows.index(paper) + 1
    L = ["# Pilot for f and eps with the plancert package (scripts/pilot_f_eps.py)", "",
         f"Setup A, coarse grid, {R} repetitions per cell, n = {NS.replace(',', ', ')}, {METHOD}; seeds "
         f"{SCEN['indep'][1]} (indep) and {SCEN['corr'][1]} (corr). Cost: total cost (execution plus labels) / "
         "always-oracle cost, mean over the three n. Sorted by the mean of the two scenarios.", "",
         "| f | eps | indep | corr | mean | max violation rate |", "|---|---|---|---|---|---|"]
    for r in rows:
        mark = " (paper)" if (r["f"], r["eps"]) == PAPER else ""
        L.append(f"| {r['f']:.1f}{mark} | {r['eps']:.2f} | {r['indep']:.3f} | {r['corr']:.3f} | {r['mean']:.3f} | "
                 f"{r['vmax']:.3f} |")
    low = [r for r in rows if r["f"] <= 0.4]
    high = [r for r in rows if r["f"] > 0.4]
    L += ["", f"The paper's setting f = {PAPER[0]}, eps = {PAPER[1]} ranks {rank} of {len(rows)}, "
          f"{paper['mean'] - best['mean']:.3f} above the cheapest (f = {best['f']:.1f}, eps = {best['eps']:.2f}).",
          f"All {len(low)} settings with f <= 0.4 are within {max(r['mean'] for r in low) - best['mean']:.3f} of the "
          f"cheapest; the {len(high)} settings with f = 0.5 are {min(r['mean'] for r in high) - best['mean']:.3f} to "
          f"{max(r['mean'] for r in high) - best['mean']:.3f} above it. No setting violated in any repetition."
          if max(r["vmax"] for r in rows) == 0 else
          f"All {len(low)} settings with f <= 0.4 are within {max(r['mean'] for r in low) - best['mean']:.3f} of the "
          f"cheapest."]
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    os.makedirs(OUT, exist_ok=True)
    make_universes()
    jobs = [(name, f, e) for name in SCEN for f in FS for e in EPS]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for out in ex.map(run_one, jobs):
            print("done", os.path.relpath(out, ROOT), flush=True)
    summarize()


if __name__ == "__main__":
    main()

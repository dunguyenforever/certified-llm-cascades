"""Summarize the setting-matched replays (P4): Stretto's targets and profiling-sample sizes on W2 and W4.

    bash results/P4_settings/run_all.sh        # the replays (no model calls)
    python scripts/make_p4_settings.py         # writes results/P4_settings/summary.md

Reads results/P4_settings/{W2_t*_fine,W4_t*_join}_summary.csv and _run.json. Per cell (workload, target, n,
method): violation rate with its Wilson 95% interval, mean total cost (execution plus labels) as a fraction of the
always-oracle plan and in absolute units, and the oracle-fallback rate.
"""
import csv
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "P4_settings")
RUNS = [(w, t, f"{w}_t{t}_{g}") for w, g in (("W2", "fine"), ("W4", "join")) for t in ("50", "70", "90")]
ORDER = ["B1 oracle", "B2 fixed", "B6 posterior", "B7 grid LTT", "PlanCert frontier K=8"]


def main():
    lines = ["# P4: setting-matched replays (Stretto's targets and sample sizes)", "",
             "Written by `scripts/make_p4_settings.py` from `results/P4_settings/*_summary.csv` and `*_run.json`.",
             "Replays of the cached universes, no model calls. Targets T_R = T_P = tau, delta = 0.05 (B6 thus uses",
             "credibility 0.95, Stretto's level), R = 400 repetitions, seed 20261105, uniform samples with replacement.",
             "Violation: delivered plan has recall or precision below tau against the cached oracle. Cost: execution",
             "plus labels; `cost/B1` is the fraction of the always-oracle plan, `cost` the absolute mean in cost units.",
             ""]
    for w, t, stem in RUNS:
        p = os.path.join(ROOT, stem)
        if not os.path.exists(p + "_summary.csv"):
            lines += [f"## {w}, tau = 0.{t}: MISSING ({stem}_summary.csv)", ""]
            continue
        run = json.load(open(p + "_run.json", encoding="utf8"))
        a = run["args"]
        oc = run["oracle_plan_cost"]
        rows = list(csv.DictReader(open(p + "_summary.csv", newline="", encoding="utf8")))
        rows.sort(key=lambda r: (int(r["n_cal"]), ORDER.index(r["method"]) if r["method"] in ORDER else 99))
        lines += [f"## {w}, tau = 0.{t} (`{stem}`)", "",
                  f"grid `{a['grid']}` ({run['grid_size']} plans), delta = {a['delta']}, R = {a['R']}, "
                  f"oracle plan cost {oc:g}, hindsight best feasible execution cost / oracle "
                  f"{run['hindsight_exec_cost_ratio']}", "",
                  "| n | method | violation | Wilson 95% | cost/B1 | cost | fallback |",
                  "|---:|---|---:|---|---:|---:|---:|"]
        for r in rows:
            v, lo, hi = float(r["violation_rate"]), float(r["wilson_lo"]), float(r["wilson_hi"])
            flag = " **>delta**" if lo > float(a["delta"]) else ""
            c = float(r["mean_cost_ratio"])
            lines.append(f"| {r['n_cal']} | {r['method']} | {v:.4f}{flag} | [{lo:.4f}, {hi:.4f}] | {c:.4f} | "
                         f"{c * oc:,.0f} | {float(r['oracle_fallback']):.4f} |")
        lines.append("")
    lines += ["`**>delta**`: the Wilson interval lies entirely above delta.", ""]
    out = os.path.join(ROOT, "summary.md")
    open(out, "w", encoding="utf8").write("\n".join(lines))
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()

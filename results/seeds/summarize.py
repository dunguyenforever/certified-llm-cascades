"""Extra-seed replays (exploratory): seed 20261105 (the frozen runs) against the new seeds, with Wilson intervals.

    python -I results/seeds/summarize.py      # writes results/seeds/summary.md and summary.csv
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from plancert.replay import wilson  # noqa: E402

W2M = ["B4 even split", "B6 posterior", "B7 grid LTT", "PlanCert frontier K=8"]
W4M = ["B1 oracle", "B2 fixed", "B4 even split", "B6 posterior", "B7 grid LTT", "PlanCert frontier K=8",
       "PlanCert frontier K=16"]
STUDIES = [("W2 fine grid", W2M, [("20261105", "results/W2_fine_summary.csv"),
                                  ("20261205", "results/seeds/W2_fine_seed20261205_summary.csv"),
                                  ("20261305", "results/seeds/W2_fine_seed20261305_summary.csv")]),
           ("W4 join grid", W4M, [("20261105", "results/W4_join_summary.csv"),
                                  ("20261205", "results/seeds/W4_join_seed20261205_summary.csv")])]


def load(path):
    with open(os.path.join(ROOT, path), encoding="utf8") as f:
        return {(int(r["n_cal"]), r["method"]): r for r in csv.DictReader(f)}


def main():
    md = ["# Extra replay seeds (exploratory)", "",
          "Not part of the frozen hypotheses: the same replays as the paper's W2 fine grid (`results/W2_fine`) and",
          "W4 join (`results/W4_join`), with only the seed changed. R = 400 per cell; violation = recall or precision",
          "below 0.9 against the cached oracle; Wilson 95% intervals from `plancert.replay.wilson`; cost as a",
          "fraction of B1. \"pooled\" adds the violations of every seed (independent repetitions). Source CSVs are",
          "named under each table. Built by `results/seeds/summarize.py` from the run of `results/seeds/run_seeds.sh`.",
          ""]
    out = []
    for name, methods, runs in STUDIES:
        have = [(s, p) for s, p in runs if os.path.exists(os.path.join(ROOT, p))]
        data = {s: load(p) for s, p in have}
        ns = sorted({n for d in data.values() for n, _ in d})
        seeds = [s for s, _ in have]
        md += [f"## {name}", "", "| method | n | " + " | ".join(f"seed {s}: viol [Wilson] / cost" for s in seeds)
               + " | pooled viol [Wilson] | max cost diff |", "|" + "---|" * (len(seeds) + 4)]
        for m in methods:
            for n in ns:
                cells, k_all, r_all, costs = [], 0, 0, []
                for s in seeds:
                    r = data[s].get((n, m))
                    if r is None:
                        cells.append("-")
                        continue
                    runs_ = int(r["runs"])
                    k = round(float(r["violation_rate"]) * runs_)
                    lo, hi = wilson(k, runs_)
                    c = float(r["mean_cost_ratio"])
                    cells.append(f"{k / runs_:.3f} [{lo:.3f}, {hi:.3f}] / {c:.3f}")
                    k_all, r_all = k_all + k, r_all + runs_
                    costs.append(c)
                    out.append({"study": name, "seed": s, "n": n, "method": m, "runs": runs_, "violations": k,
                                "violation_rate": round(k / runs_, 4), "wilson_lo": round(lo, 4),
                                "wilson_hi": round(hi, 4), "mean_cost_ratio": c,
                                "oracle_fallback": r["oracle_fallback"]})
                if not costs:
                    continue
                lo, hi = wilson(k_all, r_all)
                md.append(f"| {m} | {n} | " + " | ".join(cells) +
                          f" | {k_all / r_all:.3f} [{lo:.3f}, {hi:.3f}] ({k_all}/{r_all}) | {max(costs) - min(costs):.3f} |")
        md += ["", "Sources: " + ", ".join(f"`{p}`" for _, p in have), ""]
    with open(os.path.join(HERE, "summary.md"), "w", encoding="utf8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(HERE, "summary.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("\n".join(md))


if __name__ == "__main__":
    main()

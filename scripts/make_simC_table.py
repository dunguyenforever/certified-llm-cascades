"""Build the simulated proxy-strength / target table (tab:simC) from results/, with the plancert package numbers
(estimated-cost selection). Same layout as the table added in main3. No number is typed by hand.

Inputs (written by the simC block of scripts/paper_sim_tables.sh):
    table4_indep  (reference: tau = 0.9, proxy of Table simA)
    simC_weak, simC_weakest, simC_t80, simC_t95

    python scripts/make_simC_table.py   -> results/tables/simC_table.tex, and a plain-text summary on stdout
"""
import csv
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "tables")

CFG = [(r"Reference: $\tau=0.9$, proxy of Table~\ref{tab:simA}", "table4_indep"),
       (r"Weaker proxy ($\tau=0.9$)", "simC_weak"),
       (r"Weakest proxy ($\tau=0.9$)", "simC_weakest"),
       (r"Low targets $\tau=0.8$", "simC_t80"),
       (r"High targets $\tau=0.95$", "simC_t95")]
METHODS = [("B2 fixed", "B2"), ("B4 even split", "B4"), ("B6 posterior", "B6"), ("B7 grid LTT", "B7"),
           ("PlanCert frontier K=8", r"\plancert{}")]
NS = (800, 1600)


def load(name):
    rows = list(csv.DictReader(open(os.path.join(RES, name + "_summary.csv"), encoding="utf8")))
    run = json.load(open(os.path.join(RES, name + "_run.json")))
    return rows, run


def get(rows, method, n):
    for r in rows:
        if r["method"] == method and int(r["n_cal"]) == n:
            return r
    raise KeyError((method, n))


def main():
    runs = None
    L = [r"\begin{table}[t]", r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}"]
    body, summary = [], []
    for label, name in CFG:
        rows, run = load(name)
        runs = runs or rows[0]["runs"]
        for i, n in enumerate(NS):
            cells = [f"{float(get(rows, m, n)['violation_rate']):.3f} / {float(get(rows, m, n)['mean_cost_ratio']):.2f}"
                     for m, _ in METHODS]
            hind = f"{run['hindsight_exec_cost_ratio']:.2f}" if i == 0 else ""
            body.append((label if i == 0 else "") + f" & {n} & " + " & ".join(cells) + f" & {hind} \\\\")
            for m, short in METHODS:
                r = get(rows, m, n)
                summary.append(f"{name:14s} n={n:5d} {short:12s} viol={float(r['violation_rate']):.3f} "
                               f"[{float(r['wilson_lo']):.3f},{float(r['wilson_hi']):.3f}] "
                               f"cost={float(r['mean_cost_ratio']):.3f} fallback={float(r['oracle_fallback']):.3f}")
        summary.append(f"{name:14s} hindsight exec cost = {run['hindsight_exec_cost_ratio']:.3f}")
        body.append(r"\bottomrule" if name == CFG[-1][1] else r"\midrule")
    L += [r"\caption{Simulated, setup A (indep, 2304 plans), proxy strength and targets varied, " + runs +
          r" repetitions. Cell: violation rate / total cost as a fraction of the always-oracle cost. The last column is "
          r"the hindsight execution cost, which excludes labels. Every method picks among its admissible plans by cost "
          r"estimated on the calibration sample. Positive scores are Beta$(a,b)$ and negative scores Beta$(b,a)$; the "
          r"reference proxy has $(a,b)=(4,2)$ and $(3,1.6)$ for the two filters, the weaker one $(3,2)$ and $(2.6,1.8)$, "
          r"the weakest $(2.5,2)$ and $(2.2,1.8)$.}\label{tab:simC}",
          r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}llccccc|c@{}}", r"\toprule",
          r"Setting & $n$ & " + " & ".join(s for _, s in METHODS) + r" & hind. \\", r"\midrule"]
    L += body + [r"\end{tabular}}", r"\end{table}"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "simC_table.tex"), "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()

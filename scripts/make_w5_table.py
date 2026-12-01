"""Build the W5 results table (tab:w5) from results/W5/W5_filter_join_{summary,raw}.csv. No number is typed by hand.

    python scripts/make_w5_table.py      -> results/tables/W5_table.tex
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_w4_table import METHODS, fmt_f, fmt_v, rnd, tex_int, wilson_note  # noqa: E402

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
BASE = os.path.join(RES, "W5", "W5_filter_join")


def main():
    rows = list(csv.DictReader(open(BASE + "_summary.csv", encoding="utf8")))
    raw = list(csv.DictReader(open(BASE + "_raw.csv", encoding="utf8")))
    run = json.load(open(BASE + "_run.json", encoding="utf8"))
    B1 = run["oracle_plan_cost"]
    ns = sorted({int(r["n_cal"]) for r in rows})
    get = {(r["method"], int(r["n_cal"])): r for r in rows}
    head = "PlanCert frontier K=8"
    lab = {n: sum(float(r["label_cost"]) for r in raw if r["method"] == head and int(r["n_cal"]) == n)
           / sum(1 for r in raw if r["method"] == head and int(r["n_cal"]) == n) / B1 for n in ns}
    labels = ", ".join(f"${lab[n]:.2f}$" for n in ns)
    L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
         r"\caption{W5 (a filter on the left review, then the W4 join, $N=" + tex_int(90000) + r"$ pairs, "
         + tex_int(run["grid_size"]) + r" plans), $\Tr=\Tp=0.9$, $\delta=0.1$, $R=" + str(rows[0]["runs"])
         + r"$. Cell: violation rate / total cost (execution plus labels) as a fraction of B1 / oracle-fallback "
         r"rate. The filter is labeled once per distinct left review in the sample and the join once per sampled "
         r"pair; labels alone cost " + labels + r" of B1. The hindsight-optimal execution costs $"
         + f"{run['hindsight_exec_cost_ratio']:.3f}" + r"$. " + wilson_note(get, ns, METHODS)
         + r"}\label{tab:w5}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}l" + "c" * len(ns) + r"@{}}", r"\toprule",
         "Method & " + " & ".join(f"$n={n:,}$".replace(",", "{,}") for n in ns) + r" \\", r"\midrule"]
    for m, label in METHODS:
        cells = []
        for n in ns:
            r = get[(m, n)]
            v = float(r["violation_rate"])
            vs = fmt_v(v)
            if v > 0.1:
                vs = r"\textbf{" + vs + "}"
            cells.append(f"{vs} / {rnd(r['mean_cost_ratio'], 2)} / {fmt_f(float(r['oracle_fallback']))}")
        L.append(label + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    os.makedirs(os.path.join(RES, "tables"), exist_ok=True)
    with open(os.path.join(RES, "tables", "W5_table.tex"), "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote results/tables/W5_table.tex")


if __name__ == "__main__":
    main()

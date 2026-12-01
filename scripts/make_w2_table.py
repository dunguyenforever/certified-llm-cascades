"""Build the W2 results table (tab:w2) and Figure fig:w2 from the stored replay outputs. No number is typed by hand.

    python scripts/make_w2_table.py      -> results/tables/W2_table.tex, results/tables/W2_figure.tex

Inputs: results/W2_fine_summary.csv, results/W2_fine_run.json, data/W2/meta.json (for N).
A calibration unit is labeled on both predicates, so it is charged two oracle calls.
"""
import csv
import json
import os
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
METHODS = [("B2 fixed", r"B2 Fixed (no guarantee)"), ("B4 even split", r"B4 Even split"),
           ("B6 posterior", r"B6 Posterior"), ("B7 grid LTT", r"B7 Grid LTT"),
           ("PlanCert frontier K=8", r"\plancert{} $K=8$"), ("PlanCert frontier K=16", r"\plancert{} $K=16$")]
FIG = [("B4 even split", "B4", "gray, mark=o"), ("B6 posterior", "B6", "orange!80!black, mark=triangle"),
       ("B7 grid LTT", "B7", "blue!70!black, mark=square"),
       ("PlanCert frontier K=8", r"\plancert{}", "red!80!black, thick, mark=*")]
LABEL_CALLS = 2


def rnd(x, d):
    """Round half up on the decimal value as stored in the CSV (0.575 -> 0.58), not on its binary float."""
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def fmt_v(x):
    return "0" if x == 0 else rnd(x, 3)


def fmt_f(x):
    return "0" if x == 0 else ("1.00" if x == 1 else rnd(x, 2))


def tex_int(n):
    return f"{n:,}".replace(",", "{,}")


def universe_size():
    """N from the cached universe if it is built, else from the exported unit list (a fresh clone has no data/)."""
    meta = os.path.join(ROOT, "data", "W2", "meta.json")
    if os.path.exists(meta):
        return json.load(open(meta))["N"]
    with open(os.path.join(ROOT, "workloads", "W2", "all", "units.csv"), encoding="utf8") as f:
        return sum(1 for _ in f) - 1


def wilson_note(get, ns, methods):
    """Caption sentence: Wilson 95% intervals of the table's violation rates, as stored in the summary CSV."""
    cells = [get[(m, n)] for m, _ in methods for n in ns]
    count = lambda r: round(float(r["violation_rate"]) * int(r["runs"]))
    zero = sorted({rnd(r["wilson_hi"], 4) for r in cells if count(r) == 0})
    one = sorted({rnd(r["wilson_hi"], 3) for r in cells if count(r) == 1})
    s = r"Wilson 95\% intervals: upper bound $" + "$, $".join(zero) + r"$ at 0 violations"
    if one:
        s += r" and $" + "$, $".join(one) + r"$ at 1"
    for m, label in methods:
        if any(count(get[(m, n)]) > 1 for n in ns):
            s += "; " + label.split()[0] + r", by $n$: " + ", ".join(
                f"$[{rnd(get[(m, n)]['wilson_lo'], 3)},{rnd(get[(m, n)]['wilson_hi'], 3)}]$" for n in ns)
    return s + "."


def main():
    rows = list(csv.DictReader(open(os.path.join(RES, "W2_fine_summary.csv"), encoding="utf8")))
    run = json.load(open(os.path.join(RES, "W2_fine_run.json")))
    N = universe_size()
    B1 = run["oracle_plan_cost"]
    hind = run["hindsight_exec_cost_ratio"]
    ns = sorted({int(r["n_cal"]) for r in rows})
    get = {(r["method"], int(r["n_cal"])): r for r in rows}
    lab = {n: LABEL_CALLS * n / B1 for n in ns}
    labels = ", ".join(f"${lab[n]:.2f}$" for n in ns[:-1]) + f" and ${lab[ns[-1]]:.2f}$"

    L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
         r"\caption{W2 (two filters, $N=" + tex_int(N) + r"$), fine grid ($" + tex_int(run["grid_size"])
         + r"$ plans), $\Tr=\Tp=0.9$, $\delta=0.1$, $R=" + str(rows[0]["runs"]) + r"$. Cell: violation rate / "
         r"total cost (execution plus labels) as a fraction of B1 / oracle-fallback rate. Labels alone "
         r"cost " + labels + r"; the hindsight-optimal execution costs $" + f"{hind:.3f}" + r"$. "
         + wilson_note(get, ns, METHODS)
         + r" B4 and B6 are our reimplementations in the spirit of BARGAIN and Stretto, not their code."
         r"}\label{tab:w2}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}l" + "c" * len(ns) + r"@{}}", r"\toprule",
         "Method & " + " & ".join(f"$n={tex_int(n)}$" for n in ns) + r" \\", r"\midrule"]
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

    xt = ",".join(str(n) for n in ns)
    F = [r"\begin{figure}[t]", r"\centering", r"\begin{tikzpicture}",
         r"\begin{axis}[width=\columnwidth, height=4.6cm, xmode=log, log basis x=2, xtick={" + xt + r"}, "
         r"xticklabels={" + xt + r"}, xlabel={calibration size $n$}, ylabel={total cost / B1}, ymin=0, ymax=1.3, "
         r"legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, legend columns=3, draw=none}, "
         r"tick label style={font=\scriptsize}, label style={font=\scriptsize}]",
         r"\addplot[black, dashed, mark=none, domain=" + f"{ns[0]}:{ns[-1]}" + r", samples=2] {1.0}; "
         r"\addlegendentry{B1}"]
    for m, name, style in FIG:
        pts = " ".join(f"({n},{float(get[(m, n)]['mean_cost_ratio']):.3f})" for n in ns)
        F.append(r"\addplot[" + style + r"] coordinates {" + pts + r"}; \addlegendentry{" + name + "}")
    pts = " ".join(f"({n},{lab[n] + hind:.3f})" for n in ns)
    F.append(r"\addplot[black!50, dotted, thick, mark=none] coordinates {" + pts
             + r"}; \addlegendentry{labels + hindsight}")
    pc = {n: float(get[("PlanCert frontier K=8", n)]["mean_cost_ratio"]) for n in ns}
    F += [r"\end{axis}", r"\end{tikzpicture}",
          r"\Description{Line chart of total cost as a fraction of the always-oracle plan against calibration "
          r"sizes " + ", ".join(str(n) for n in ns) + r". PlanCert costs " + ", ".join(f"{pc[n]:.2f}" for n in ns)
          + r"; the even split B4 and the grid correction B7 cost more than the oracle plan at the smallest size; "
          r"the same-sample posterior B6 is the cheapest line; a dotted lower bound of labels plus the hindsight "
          r"plan rises from " + f"{lab[ns[0]] + hind:.2f} to {lab[ns[-1]] + hind:.2f}" + r".}",
          r"\caption{W2, fine grid: total cost against calibration size. The dotted line is the cost of labels plus "
          r"the hindsight-optimal execution, a lower bound for any method that spends $n$ labels. B6 is the only "
          r"method above $\delta$ in violation rate (Table~\ref{tab:w2}).}\label{fig:w2}", r"\end{figure}"]

    os.makedirs(os.path.join(RES, "tables"), exist_ok=True)
    for name, lines in (("W2_table.tex", L), ("W2_figure.tex", F)):
        with open(os.path.join(RES, "tables", name), "w", encoding="utf8") as f:
            f.write("\n".join(lines) + "\n")
        print("wrote results/tables/" + name)


if __name__ == "__main__":
    main()

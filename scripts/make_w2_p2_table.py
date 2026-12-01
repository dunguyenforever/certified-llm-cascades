"""Build the exploratory W2 table (tab:w2p2: weaker proxies and targets 0.8 / 0.95, post-freeze) from
results/P2/*_summary.csv. No number is typed by hand.

    python scripts/make_w2_p2_table.py      -> results/tables/W2_p2_table.tex

The runs are made by scripts/make_w2_weak.py and run_replay.py (commands in results/P2/SUMMARY.md).
"""
import csv
import json
import os
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
SETTINGS = [("P2/W2_t80_fine", r"Haiku proxy, $\Tr=\Tp=0.8$"),
            ("P2/W2_t95_fine", r"Haiku proxy, $\Tr=\Tp=0.95$"),
            ("P2/W2_weak_fine", r"Trained embedding proxy, $0.9$"),
            ("P2/W2_weakest_fine", r"Zero-shot embedding proxy, $0.9$")]
METHODS = [("B2 fixed", r"B2 Fixed (no guarantee)"), ("B4 even split", r"B4 Even split"),
           ("B6 posterior", r"B6 Posterior"), ("B7 grid LTT", r"B7 Grid LTT"),
           ("PlanCert frontier K=8", r"\plancert{} $K=8$")]


def rnd(x, d):
    """Round half up on the decimal value as stored in the CSV, not on its binary float."""
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def fmt_v(x):
    return "0" if x == 0 else ("1.00" if x == 1 else rnd(x, 3))


def fmt_f(x):
    return "0" if x == 0 else ("1.00" if x == 1 else rnd(x, 2))


def main():
    ns = None
    body = []
    for tag, title in SETTINGS:
        rows = list(csv.DictReader(open(os.path.join(RES, tag + "_summary.csv"), encoding="utf8")))
        run = json.load(open(os.path.join(RES, tag + "_run.json")))
        ns = sorted({int(r["n_cal"]) for r in rows})
        get = {(r["method"], int(r["n_cal"])): r for r in rows}
        body.append(r"\multicolumn{4}{@{}l}{\emph{" + title + r"} (hindsight execution $"
                    + rnd(run["hindsight_exec_cost_ratio"], 2) + r"$)} \\")
        for m, label in METHODS:
            cells = []
            for n in ns:
                r = get[(m, n)]
                v = float(r["violation_rate"])
                vs = fmt_v(v)
                if v > 0.1:
                    vs = r"\textbf{" + vs + "}"
                cells.append(f"{vs} / {rnd(r['mean_cost_ratio'], 2)} / {fmt_f(float(r['oracle_fallback']))}")
            body.append(r"\quad " + label + " & " + " & ".join(cells) + r" \\")
        body.append(r"\addlinespace[2pt]")
    body.pop()
    L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
         r"\caption{W2, exploratory runs made after the hypothesis file was frozen (not part of its decision rules): "
         r"other targets with the Haiku proxy, and two weaker local proxies at $\Tr=\Tp=0.9$. Fine grid "
         r"($28{,}900$ plans), $\delta=0.1$, $R=" + rows[0]["runs"] + r"$, Opus labels as in Table~\ref{tab:w2}. "
         r"Each cell: violation rate / total cost as a fraction of B1 / fallback rate to the oracle plan. Bold: "
         r"violation rate above $\delta$. Both weaker proxies score the MiniLM embedding of the conversation, "
         r"rank-normalized, and are charged the Haiku stage cost; one is the cosine to the predicate question, the "
         r"other a logistic regression fit on the 300 pilot units.}\label{tab:w2p2}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}l" + "c" * len(ns) + r"@{}}", r"\toprule",
         "Method & " + " & ".join(f"$n={n:,}$".replace(",", "{,}") for n in ns) + r" \\", r"\midrule"]
    L += body + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    out = os.path.join(RES, "tables", "W2_p2_table.tex")
    open(out, "w", encoding="utf8").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()

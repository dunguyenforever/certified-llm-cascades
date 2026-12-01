"""Build the W4 results table (tab:w4) from results/W4_join_summary.csv. No number is typed by hand.

    python scripts/make_w4_table.py      -> results/tables/W4_table.tex

If results/W4_join_gold_summary.csv exists (the same replay run with --h8, scoring every delivered plan also
against the Rotten Tomatoes gold labels), the caption is unchanged and a plain-text summary of the gold-label
violation rates is printed for the text.
"""
import csv
import json
import os
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
METHODS = [("B2 fixed", r"B2 Fixed (no guarantee)"), ("B4 even split", r"B4 Even split"),
           ("B6 posterior", r"B6 Posterior"), ("B7 grid LTT", r"B7 Grid LTT"),
           ("PlanCert frontier K=8", r"\plancert{} $K=8$"), ("PlanCert frontier K=16", r"\plancert{} $K=16$"),
           ("PlanCert fixed-seq IUT", r"\plancert{} fixed-seq.")]


def rnd(x, d):
    """Round half up on the decimal value as stored in the CSV (0.575 -> 0.58), not on its binary float."""
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def fmt_v(x):
    return "0" if x == 0 else rnd(x, 3)


def fmt_f(x):
    return "0" if x == 0 else ("1.00" if x == 1 else rnd(x, 2))


def tex_int(n):
    return f"{int(n):,}".replace(",", "{,}")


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
    rows = list(csv.DictReader(open(os.path.join(RES, "W4_join_summary.csv"), encoding="utf8")))
    run = json.load(open(os.path.join(RES, "W4_join_run.json")))
    N = run["oracle_plan_cost"]          # B1 makes one oracle call per pair, so this is the number of pairs
    ns = sorted({int(r["n_cal"]) for r in rows})
    get = {(r["method"], int(r["n_cal"])): r for r in rows}
    labels = ", ".join(f"${n / N:.2f}$" for n in ns)
    L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
         r"\caption{W4 (one join over Rotten Tomatoes reviews, $N=" + tex_int(N) + r"$ pairs, " + f"{run['grid_size']}"
         + r" plans), $\Tr=\Tp=0.9$, $\delta=0.1$, $R=" + str(rows[0]["runs"]) + r"$. Cell: violation rate / "
         r"total cost (execution plus labels) as a fraction of B1 / oracle-fallback rate. Labels alone "
         r"cost " + labels + r"; the hindsight-optimal execution costs $"
         + f"{run['hindsight_exec_cost_ratio']:.3f}" + r"$. " + wilson_note(get, ns, METHODS)
         + r" With one operator, B4 is a Bonferroni test "
         r"over the same grid as B7, with $\delta$ split between a recall test and a false-accept test. B4 and B6 are "
         r"our reimplementations in the spirit of BARGAIN and Stretto, not their code.}\label{tab:w4}",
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
    with open(os.path.join(RES, "tables", "W4_table.tex"), "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote results/tables/W4_table.tex")

    gpath = os.path.join(RES, "W4_join_raw.csv").replace("W4_join_raw", "W4_join_gold_raw")
    if os.path.exists(gpath):
        graw = list(csv.DictReader(open(gpath, encoding="utf8")))
        col = next(c for c in graw[0] if c.startswith("viol_"))
        prim = {(r["method"], r["n_cal"], r["rep"]): r for r in
                csv.DictReader(open(os.path.join(RES, "W4_join_raw.csv"), encoding="utf8"))}
        same = all(prim[(r["method"], r["n_cal"], r["rep"])]["cost_ratio"] == r["cost_ratio"] for r in graw)
        print(f"gold run reproduces the primary run's plans and costs: {same}")
        for m, _ in METHODS:
            for n in ns:
                rs = [r for r in graw if r["method"] == m and int(r["n_cal"]) == n]
                print(f"  gold violation {m:26s} n={n:6d}: {sum(int(float(r[col])) for r in rs) / len(rs):.4f}")


if __name__ == "__main__":
    main()

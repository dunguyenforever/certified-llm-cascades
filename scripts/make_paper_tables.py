"""Build LaTeX for the simulated Tables 4-6 from results/ (written by scripts/paper_sim_tables.sh), plus a
markdown comparison with the numbers in the original sim/ outputs. No number is typed by hand.

    python scripts/make_paper_tables.py            -> results/tables/simA_table.tex, simB_table.tex, compare.md
"""
import csv
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "tables")

ROWS_A = [("B2 fixed", "B2 Fixed thresholds (no certificate)", "Fixed(0.2,0.8)"),
          ("B4 even split", "B4-style even split, union bound", "EvenSplit+union"),
          ("B6 posterior", "B6-style posterior, same sample", "Posterior(same sample)"),
          ("B7 grid LTT", "B7 Bonferroni over the grid", "LTT-Bonf(grid)"),
          ("PlanCert path Bonferroni", r"\plancert{}, Bonferroni over path", "Ours-Bonf(path)"),
          ("PlanCert fixed-seq delta/2", r"\plancert{}, fixed sequence, $\delta/2$ split", "Ours-FS(delta/2 split)"),
          ("PlanCert fixed-seq IUT", r"\plancert{}, fixed sequence, IUT", "Ours-FS(IUT)"),
          ("PlanCert fixed-seq 2-fold", r"\plancert{}, fixed sequence, 2-fold", "Ours-FS(2-fold)"),
          ("PlanCert frontier K=8", r"\plancert{}, frontier $K=8$", "Ours-Frontier(K=8)"),
          ("PlanCert frontier K=16", r"\plancert{}, frontier $K=16$", "Ours-Frontier(K=16)")]
FINE = ["B6 posterior", "B7 grid LTT", "PlanCert fixed-seq IUT", "PlanCert frontier K=8"]


def load(name):
    p = os.path.join(RES, name)
    return list(csv.DictReader(open(p, encoding="utf8"))) if os.path.exists(p) else []


def hind(name):
    p = os.path.join(RES, name + "_run.json")
    return json.load(open(p))["hindsight_exec_cost_ratio"] if os.path.exists(p) else None


def runs_of(rows):
    return rows[0]["runs"] if rows else "?"


def cell(r, fb=False):
    if r is None:
        return "--"
    s = f"{float(r['violation_rate']):.3f} / {float(r['mean_cost_ratio']):.2f}"
    return s + (f" [{float(r['oracle_fallback']):.2f}]" if fb else "")


def get(rows, method, n):
    for r in rows:
        if r["method"] == method and int(r["n_cal"]) == n:
            return r
    return None


def table4():
    ind, cor = load("table4_indep_summary.csv"), load("table4_corr_summary.csv")
    ns = [400, 800, 1600]
    L = [r"\begin{table*}[t]", r"\centering\small",
         r"\caption{Simulated, setup A (two filters, $10^5$ rows, 2304 plans, $\Tr=\Tp=0.9$, $\delta=0.1$). Each cell: "
         r"violation rate / total cost (execution plus calibration labels) as a fraction of the always-oracle cost, over "
         + runs_of(ind) + r" repetitions. The standard error of a violation rate near $0.1$ is about $0.015$. Calibration "
         r"size $n$ in rows. Every method picks among its admissible plans by cost estimated on the calibration sample.}",
         r"\label{tab:simA}", r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{indep} & \multicolumn{3}{c}{corr} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         "Method & " + " & ".join(f"$n={n}$" for n in ns * 2) + r" \\", r"\midrule"]
    for key, label, _ in ROWS_A:
        L.append(label + " & " + " & ".join(cell(get(rows, key, n)) for rows in (ind, cor) for n in ns) + r" \\")
    hi, hc = hind("table4_indep"), hind("table4_corr")
    L += [r"\midrule", r"Hindsight best feasible plan, execution only & \multicolumn{3}{c}{%.2f} & \multicolumn{3}{c}{%.2f} \\"
          % (hi or float("nan"), hc or float("nan")), r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L)


def table5():
    rows = load("table5_summary.csv")
    ns = [400, 800, 1600]
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Simulated, setup A, indep scenario, finer grid ($28{,}900$ plans), " + runs_of(rows) +
         r" repetitions. Cell: violation rate / cost ratio. Only the methods listed were run.}", r"\label{tab:simAfine}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}lccc@{}}", r"\toprule",
         "Method & " + " & ".join(f"$n={n}$" for n in ns) + r" \\", r"\midrule"]
    lab = {k: l for k, l, _ in ROWS_A}
    for key in FINE:
        L.append(lab[key] + " & " + " & ".join(cell(get(rows, key, n)) for n in ns) + r" \\")
    h = hind("table5")
    L += [r"\midrule", r"Hindsight best feasible plan, execution only & \multicolumn{3}{c}{%.2f} \\" % (h or float("nan")),
          r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L)


def table6():
    ns = [20000, 80000, 160000]
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Simulated, setup B (one join, $10^6$ pairs, 0.5\% positives, $\Tr=0.9$, $\delta=0.1$). Cell: violation "
         r"rate / total cost as a fraction of the always-oracle cost, with the share of repetitions that fell back to the "
         r"oracle plan in brackets. Betting test unless stated.}\label{tab:simB}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}llccc@{}}", r"\toprule",
         r"Precision target & Design & $n=2\!\times\!10^4$ & $8\!\times\!10^4$ & $1.6\!\times\!10^5$ \\", r"\midrule"]
    for tag, pt in (("p90", "0.9"), ("none", "none")):
        un, im = load(f"table6_{tag}_uniform_summary.csv"), load(f"table6_{tag}_importance_summary.csv")
        for rows, key, name in ((un, "PlanCert frontier K=8", "uniform"), (im, "PlanCert frontier K=8", "importance"),
                                (un, "PlanCert frontier K=8 hoeffding", "uniform, Hoeffding")):
            L.append(f"{pt} & {name} & " + " & ".join(cell(get(rows, key, n), True) for n in ns) + r" \\")
        L.append(r"\midrule")
    h9, h0 = hind("table6_p90_uniform"), hind("table6_none_uniform")
    L += [r"\multicolumn{5}{@{}l}{Hindsight best feasible execution cost: %.3f (precision 0.9), %.3f (recall only).} \\"
          % (h9 or float("nan"), h0 or float("nan")), r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L)


def compare():
    sim = os.path.join(ROOT, "sim")
    old = lambda f: list(csv.DictReader(open(os.path.join(sim, f)))) if os.path.exists(os.path.join(sim, f)) else []
    out = ["# New (plancert package) vs original sim/ numbers", "",
           "Cell: violation rate / cost ratio, old -> new. Differences come from estimated-cost selection, new data "
           "realizations, and Monte Carlo noise (SE of a rate near 0.1 is about 0.015 at 400 reps).", ""]
    for title, newf, oldf, ns, keys in (
            ("Table 4 indep", "table4_indep_summary.csv", "results_simA_indep_coarse.csv", [400, 800, 1600], ROWS_A),
            ("Table 4 corr", "table4_corr_summary.csv", "results_simA_corr_coarse.csv", [400, 800, 1600], ROWS_A),
            ("Table 5 fine", "table5_summary.csv", "results_simA_indep_fine.csv", [400, 800, 1600],
             [r for r in ROWS_A if r[0] in FINE])):
        new, o = load(newf), old(oldf)
        out += [f"## {title}", "", "| method | " + " | ".join(f"n={n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
        for key, _, okey in keys:
            cells = []
            for n in ns:
                a = next((r for r in o if r["method"] == okey and int(r["n_cal"]) == n), None)
                b = get(new, key, n)
                cells.append(f"{cell(a)} -> {cell(b)}")
            out.append(f"| {key} | " + " | ".join(cells) + " |")
        out.append("")
    oB = old("results_simB.csv")
    out += ["## Table 6", "", "| precision | design | " + " | ".join(f"n={n}" for n in (20000, 80000, 160000)) + " |",
            "|---|---|---|---|---|"]
    for tag, pt in (("p90", "0.9"), ("none", "0.0")):
        for des, test, nf, key in (("uniform", "betting", "uniform", "PlanCert frontier K=8"),
                                   ("IS", "betting", "importance", "PlanCert frontier K=8"),
                                   ("uniform", "hoeffding", "uniform", "PlanCert frontier K=8 hoeffding")):
            new = load(f"table6_{tag}_{nf}_summary.csv")
            cells = []
            for n in (20000, 80000, 160000):
                a = next((r for r in oB if r["precision_target"] == pt and int(r["n_cal"]) == n and r["design"] == des
                          and r["test"] == test), None)
                cells.append(f"{cell(a, True)} -> {cell(get(new, key, n), True)}")
            out.append(f"| {pt} | {des} {test} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "simA_table.tex"), "w").write(table4() + "\n" + table5() + "\n")
    open(os.path.join(OUT, "simB_table.tex"), "w").write(table6() + "\n")
    open(os.path.join(OUT, "compare.md"), "w").write(compare())
    print("wrote", OUT)

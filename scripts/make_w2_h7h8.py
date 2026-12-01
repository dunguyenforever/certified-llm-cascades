"""Score H7 (three-stage cascade) and H8 (second oracle run) on W2, HYPOTHESES.md section 7, and write the
paper table for H7.

    python scripts/make_w2_h7h8.py

Reads the universes data/W2_o2, data/W2_H, data/W2_S, data/W2_HS and the replay outputs in results/H7H8/.
Writes results/H7H8/scores.txt and results/tables/W2_h7_table.tex.
"""
import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from plancert import Universe  # noqa: E402

RES = os.path.join(ROOT, "results", "H7H8")
NS = [400, 800, 1600]
BOUND = 0.130          # H1 rule: delta + 2 SE at R = 400
PC = "PlanCert frontier K=8"
METHODS = [("B2 fixed", "B2 Fixed (no guarantee)"), ("B4 even split", "B4 Even split"), ("B6 posterior", "B6 Posterior"),
           ("B7 grid LTT", "B7 Grid LTT"), (PC, r"\plancert{} $K{=}8$")]   # second element: row label in tab:w2h7


def summary(name):
    rows = list(csv.DictReader(open(os.path.join(RES, name + "_summary.csv"), encoding="utf8")))
    return {(int(r["n_cal"]), r["method"]): r for r in rows}


def run_json(name):
    return json.load(open(os.path.join(RES, name + "_run.json"), encoding="utf8"))


def wilson_hi(p, n, z=1.96):
    c = p * n
    den = 1 + z * z / n
    return (c / n + z * z / (2 * n) + z * math.sqrt(c / n * (1 - c / n) / n + z * z / (4 * n * n))) / den


def auc(score, y):
    """Mann-Whitney AUC with average ranks for ties."""
    s = np.asarray(score)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    npos = y.sum(); nneg = len(y) - npos
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def kappa(a, b):
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe))


def f2(x):
    return f"{float(x):.2f}"


def main():
    out = []
    say = out.append

    # ------------------------------------------------------------------ H8: oracle variation
    U = Universe.load(os.path.join(ROOT, "data", "W2_o2"))
    say("== H8: second Opus run on W2 ==")
    for p in U.predicates:
        a, b = p.oracle, p.oracle2
        say(f"{p.name}: agreement {(a == b).mean():.3f}, kappa {kappa(a, b):.3f}, positives run1 {int(a.sum())} "
            f"run2 {int(b.sum())}, run1-yes/run2-no {int((a & ~b).sum())}, run1-no/run2-yes {int((~a & b).sum())}")
    y1, y2 = U.y_star(), U.y_star(second_run=True)
    say(f"|Y*| run1 {int(y1.sum())}, run2 {int(y2.sum())}, agreement on Y* membership {(y1 == y2).mean():.3f}; "
        f"recall of Y*(run1) w.r.t. Y*(run2) {(y1 & y2).sum() / y2.sum():.3f}, precision {(y1 & y2).sum() / y1.sum():.3f}")
    S = summary("W2_h8_fine")
    h8_ok = True
    for n in NS:
        cells = []
        for m, _ in [("B1 oracle", "")] + METHODS:
            r = S[(n, m)]
            v2 = float(r["viol_run2_rate"])
            cells.append(f"{m}: viol run1 {float(r['violation_rate']):.3f} run2 {v2:.3f} "
                         f"(Wilson hi {wilson_hi(v2, int(r['runs'])):.3f}), cost {f2(r['mean_cost_ratio'])}")
            if m == PC and v2 > BOUND:
                h8_ok = False
        say(f"n={n}: " + "; ".join(cells))
    say(f"H8 (PlanCert K=8 violation against run 2 <= {BOUND} at every n): {'PASS' if h8_ok else 'FAIL'}")

    # ------------------------------------------------------------------ H7: three-stage cascade
    say("")
    if not os.path.exists(os.path.join(RES, "W2_HS_three_summary.csv")):
        say("H7: replay outputs not there yet")
        print("\n".join(out))
        return
    say("== H7: three-stage cascade on W2 (grid 'three') ==")
    UH = Universe.load(os.path.join(ROOT, "data", "W2_HS"))
    for p in UH.predicates:
        say(f"{p.name}: stage costs {p.stage_costs} (Haiku, Sonnet; Opus = 1); AUC vs Opus run 1: "
            f"Haiku {auc(p.scores[:, 0], p.oracle):.3f}, Sonnet {auc(p.scores[:, 1], p.oracle):.3f}")
    names = {"H": "W2_H_three", "S": "W2_S_three", "HS": "W2_HS_three"}
    SS = {k: summary(v) for k, v in names.items()}
    hind = {k: run_json(v)["hindsight_exec_cost_ratio"] for k, v in names.items()}
    size = {k: run_json(v)["grid_size"] for k, v in names.items()}
    for k in names:
        say(f"{k}: {size[k]} plans, hindsight exec {hind[k]}")
        for n in NS:
            say(f"  n={n}: " + "; ".join(
                f"{m}: viol {float(SS[k][(n, m)]['violation_rate']):.3f} cost {f2(SS[k][(n, m)]['mean_cost_ratio'])} "
                f"fallback {float(SS[k][(n, m)]['oracle_fallback']):.2f}" for m, _ in METHODS))
    h7a = all(float(SS["HS"][(n, PC)]["violation_rate"]) <= BOUND for n in NS)
    lower = [n for n in NS if float(SS["HS"][(n, PC)]["mean_cost_ratio"]) < float(SS["H"][(n, PC)]["mean_cost_ratio"])]
    say(f"H7 (a) PlanCert K=8 violation on W2_HS <= {BOUND} at every n: {'PASS' if h7a else 'FAIL'}")
    say(f"H7 (b) PlanCert K=8 cost on W2_HS below W2_H at >= 1 n: {'PASS' if lower else 'FAIL'}"
        + (f" (n = {lower})" if lower else ""))
    for n in NS:
        say(f"  n={n}: HS {f2(SS['HS'][(n, PC)]['mean_cost_ratio'])} vs H {f2(SS['H'][(n, PC)]['mean_cost_ratio'])} "
            f"vs S {f2(SS['S'][(n, PC)]['mean_cost_ratio'])}")

    os.makedirs(RES, exist_ok=True)
    open(os.path.join(RES, "scores.txt"), "w", encoding="utf8").write("\n".join(out) + "\n")
    print("\n".join(out))

    # ------------------------------------------------------------------ LaTeX table (H7)
    def num(x):   # 65536 -> 65{,}536, as in the paper
        return f"{x:,}".replace(",", "{,}")

    max_viol = max(float(SS[k][(n, m)]["violation_rate"]) for k in names for n in NS for m, _ in METHODS)
    caption = (r"\caption{W2, three-stage cascade (H7). Mean total cost as a fraction of B1 for the Haiku$\to$Opus (H), "
               r"Sonnet$\to$Opus (S) and Haiku$\to$Sonnet$\to$Opus (H+S) cascades, on one per-stage grid with "
               + f"${math.isqrt(size['H'])}$ threshold pairs (${num(size['H'])}$ plans for H and S, ${num(size['HS'])}$ "
               + r"for H+S). $\Tr=\Tp=0.9$, $\delta=0.1$, $R=400$, Opus labels of the first run. No method violated in "
               + f"more than ${100 * max_viol:.1f}\\%$ of runs in any cell. "
               + r"B2 uses only the first stage. Hindsight: cheapest feasible plan on the full universe, no labels.}"
               + r"\label{tab:w2h7}")
    head = (r"\begin{table}[t]" + "\n" + r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}" + "\n" + caption + "\n"
            + r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}l" + "r" * (3 * len(NS)) + "@{}}\n\\toprule\n")
    head += " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$n={num(n)}$}}" for n in NS) + r" \\" + "\n"
    head += "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(NS))) + "\n"
    head += "Method & " + " & ".join(["H", "S", "H+S"] * len(NS)) + r" \\" + "\n\\midrule\n"
    body = ""
    for m, label in METHODS:
        cells = []
        for n in NS:
            for k in ("H", "S", "HS"):
                r = SS[k][(n, m)]
                c = f2(r["mean_cost_ratio"])
                if float(r["violation_rate"]) > 0.1:
                    c = rf"\textbf{{{c}}}$^\dagger$"
                cells.append(c)
        body += label + " & " + " & ".join(cells) + r" \\" + "\n"
    body += r"\midrule" + "\nHindsight exec. & " + " & ".join(
        [f2(hind[k]) for k in ("H", "S", "HS")] * len(NS)) + r" \\" + "\n"
    tex = ("% generated by plancert/scripts/make_w2_h7h8.py; do not edit by hand\n" + head + body
           + "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    path = os.path.join(ROOT, "results", "tables", "W2_h7_table.tex")
    open(path, "w", encoding="utf8", newline="\n").write(tex)
    print("wrote", path)


if __name__ == "__main__":
    main()

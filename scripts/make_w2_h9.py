"""Score H9 (second oracle family on W2, HYPOTHESES.md section 8) and write the paper table.

    python scripts/make_w2_h9.py

Reads data/W2_gpt (Opus run 1 as the oracle, the OpenAI model as oracle2), data/W2_gptref (the OpenAI model as
the oracle), and the replay outputs results/H9/W2_gpt_fine_* (H9 a) and results/H9/W2_gptref_fine_* (H9 b).
Writes results/H9/scores.txt and results/tables/W2_h9_table.tex.
"""
import csv
import json
import os
import statistics as st
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plancert import Universe  # noqa: E402
from make_w2_h7h8 import kappa, wilson_hi  # noqa: E402

RES = os.path.join(ROOT, "results", "H9")
NS = [400, 800, 1600]
BOUND = 0.130
TAU = 0.9
PC = "PlanCert frontier K=8"
METHODS = [("B2 fixed", "B2 Fixed (no guarantee)"), ("B4 even split", "B4 Even split"),
           ("B6 posterior", "B6 Posterior"), ("B7 grid LTT", "B7 Grid LTT"), (PC, r"\plancert{} $K=8$")]


def load(name, part):
    return list(csv.DictReader(open(os.path.join(RES, f"{name}_{part}.csv"), encoding="utf8")))


def summary(name):
    return {(int(r["n_cal"]), r["method"]): r for r in load(name, "summary")}


def shortfalls(raw, method, n, rec_col, prec_col, viol_col):
    s = [TAU - min(float(r[rec_col]), float(r[prec_col])) for r in raw
         if r["method"] == method and int(r["n_cal"]) == n and int(r[viol_col]) == 1]
    return (len(s), st.median(s), max(s)) if s else (0, 0.0, 0.0)


def main():
    out = []
    say = out.append
    U = Universe.load(os.path.join(ROOT, "data", "W2_gpt"))
    model = U.meta.get("notes", {}).get("oracle2", "OpenAI model")
    say(f"== H9: second oracle family on W2 ({model}) ==")
    for p in U.predicates:
        a, b = p.oracle, p.oracle2
        say(f"{p.name}: agreement {(a == b).mean():.3f}, kappa {kappa(a, b):.3f}, positives Opus {int(a.sum())} "
            f"new {int(b.sum())}, Opus-yes/new-no {int((a & ~b).sum())}, Opus-no/new-yes {int((~a & b).sum())}")
    y1, y2 = U.y_star(), U.y_star(second_run=True)
    say(f"N {U.N}; |Y*| Opus {int(y1.sum())}, new {int(y2.sum())}, agreement on Y* membership {(y1 == y2).mean():.3f}; "
        f"recall of Y*(Opus) w.r.t. Y*(new) {(y1 & y2).sum() / y2.sum():.3f}, precision {(y1 & y2).sum() / y1.sum():.3f}")
    notes = Universe.load(os.path.join(ROOT, "data", "W2_gptref")).meta.get("notes", {})
    say(f"mean $ per call: {notes.get('mean_cost_per_call_usd')}; dropped units: {notes.get('dropped_units_without_answer')}")

    # H9 (a): plans chosen on Opus, executed and scored with the new model
    A, rawA = summary("W2_gpt_fine"), load("W2_gpt_fine", "raw")
    ok_a = True
    say("")
    say("H9 (a): plans chosen on Opus labels; violation against Opus | against the new model (Wilson hi), "
        "median / max shortfall of the misses against the new model")
    for n in NS:
        cells = []
        for m, _ in [("B1 oracle", "")] + METHODS:
            r = A[(n, m)]
            v1, v2 = float(r["violation_rate"]), float(r["viol_run2_rate"])
            k, med, mx = shortfalls(rawA, m, n, "recall_run2", "precision_run2", "viol_run2")
            cells.append(f"{m}: {v1:.3f} | {v2:.3f} ({wilson_hi(v2, int(r['runs'])):.3f})"
                         + (f" miss {med:.4f}/{mx:.4f}" if k else "") + f", cost {float(r['mean_cost_ratio']):.2f}")
            if m == PC and v2 > BOUND:
                ok_a = False
        say(f"  n={n}: " + "; ".join(cells))
    say(f"H9 (a) PlanCert K=8 violation against the new model <= {BOUND} at every n: {'PASS' if ok_a else 'FAIL'}")

    # H9 (b): the new model as the oracle throughout
    B, rawB = summary("W2_gptref_fine"), load("W2_gptref_fine", "raw")
    hb = json.load(open(os.path.join(RES, "W2_gptref_fine_run.json"), encoding="utf8"))
    ok_b = True
    say("")
    say(f"H9 (b): the new model as the oracle; violation / total cost / fallback; hindsight exec "
        f"{hb.get('hindsight_exec_cost_ratio')}")
    for n in NS:
        cells = []
        for m, _ in METHODS:
            r = B[(n, m)]
            v = float(r["violation_rate"])
            k, med, mx = shortfalls(rawB, m, n, "recall", "precision", "violated")
            cells.append(f"{m}: {v:.3f} / {float(r['mean_cost_ratio']):.2f} / {float(r['oracle_fallback']):.2f}"
                         + (f" miss {med:.4f}/{mx:.4f}" if k else ""))
            if m == PC and v > BOUND:
                ok_b = False
        say(f"  n={n}: " + "; ".join(cells))
    say(f"H9 (b) PlanCert K=8 violation with the new oracle <= {BOUND} at every n: {'PASS' if ok_b else 'FAIL'}")

    os.makedirs(RES, exist_ok=True)
    open(os.path.join(RES, "scores.txt"), "w", encoding="utf8").write("\n".join(out) + "\n")
    print("\n".join(out))

    # LaTeX: Table tab:w2h9 as printed in the paper, caption included.
    # (a) violation against Opus / against the new model; (b) violation / cost / fallback with the new oracle
    model = str(notes.get("oracle_model") or "the new model").replace("_", r"\_")
    run_a = json.load(open(os.path.join(RES, "W2_gpt_fine_run.json"), encoding="utf8"))
    b1 = [r for key, r in list(A.items()) + list(B.items()) if key[1] == "B1 oracle"]
    b1_note = (" B1 never violates." if b1 and all(float(r["violation_rate"]) == 0 and
                                                   float(r.get("viol_run2_rate") or 0) == 0 for r in b1) else "")
    tex_int = lambda v: f"{int(v):,}".replace(",", "{,}")
    row_label = lambda label: label.replace("$K=8$", "$K{=}8$")
    L = [r"% generated by plancert/scripts/make_w2_h9.py; do not edit by hand",
         r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\caption{W2 with an oracle from a second model family (H9), OpenAI \texttt{" + model + r"} (GPT), on the "
         r"fine grid ($" + tex_int(run_a["grid_size"]) + r"$ plans), $\Tr=\Tp=0.9$, $\delta=0.1$, $R="
         + str(A[(NS[0], PC)]["runs"]) + r"$. (a) Every method chooses its plan on the Opus labels, as in "
         r"Table~\ref{tab:w2}; violation rate against Opus / against GPT, with GPT also in the oracle stage for the "
         r"second. Costs are those of Table~\ref{tab:w2}. (b) GPT is the oracle throughout: it labels the sample, runs "
         r"the oracle stage and defines $Y^\star$; violation rate / mean total cost as a fraction of B1 / oracle "
         r"fallback rate." + b1_note + r" Hindsight execution cost in (b): $"
         + f"{hb['hindsight_exec_cost_ratio']:.2f}" + r"$ ($" + f"{run_a['hindsight_exec_cost_ratio']:.2f}"
         + r"$ with Opus).}\label{tab:w2h9}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r"Method & $n=400$ & $n=800$ & $n=1{,}600$ \\", r"\midrule",
         r"\multicolumn{4}{@{}l}{\emph{(a) Plans chosen on Opus; violation against Opus / against GPT}} \\"]
    for m, label in METHODS:
        L.append(rf"\quad {row_label(label)} & " + " & ".join(
            f"{float(A[(n, m)]['violation_rate']):.3f} / {float(A[(n, m)]['viol_run2_rate']):.3f}" for n in NS) + r" \\")
    L += [r"\addlinespace[2pt]",
          r"\multicolumn{4}{@{}l}{\emph{(b) GPT as the oracle throughout; violation / total cost / fallback}} \\"]
    for m, label in METHODS:
        L.append(rf"\quad {row_label(label)} & " + " & ".join(
            f"{float(B[(n, m)]['violation_rate']):.3f} / {float(B[(n, m)]['mean_cost_ratio']):.2f} / "
            f"{float(B[(n, m)]['oracle_fallback']):.2f}" for n in NS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    open(os.path.join(ROOT, "results", "tables", "W2_h9_table.tex"), "w", encoding="utf8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

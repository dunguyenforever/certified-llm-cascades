"""Build the W6 results table (tab:w6) from the two W6 replays and results/W6/H13_scores.json. No number is typed
by hand.

    python scripts/make_w6_table.py      -> results/tables/W6_table.tex

Rows: the same-movie reference plan (Opus on every same-movie pair, every other pair rejected, no labels; scored by
scripts/score_w6.py) and B2, which are the same in both arms, then B4, B6, B7, PlanCert K = 8 and PlanCert fixed-seq
for the two-stage arm (MiniLM -> Opus) and the three-stage arm (MiniLM -> Haiku -> Opus). PlanCert K = 16 is not a
row; the caption states its largest distance from K = 8.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_w4_table import fmt_f, fmt_v, rnd, tex_int  # noqa: E402

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
W6 = os.path.join(RES, "W6")
ARMS = [("2s", "W6_2s_join", "Two stages: MiniLM, Opus", "two stages"),
        ("3s", "W6_3s_join_three", "Three stages: MiniLM, Haiku, Opus", "three stages")]
ROWS = [("B4 even split", r"B4 Even split"), ("B6 posterior", r"B6 Posterior"), ("B7 grid LTT", r"B7 Grid LTT"),
        ("PlanCert frontier K=8", r"\plancert{} $K=8$"), ("PlanCert fixed-seq IUT", r"\plancert{} fixed-seq.")]


def cell(r):
    v = float(r["violation_rate"])
    vs = fmt_v(v)
    if v > 0.1:
        vs = r"\textbf{" + vs + "}"
    return f"{vs} / {rnd(r['mean_cost_ratio'], 2)} / {fmt_f(float(r['oracle_fallback']))}"


def main():
    data = {}
    for arm, base, _, _ in ARMS:
        rows = list(csv.DictReader(open(os.path.join(W6, base + "_summary.csv"), encoding="utf8")))
        run = json.load(open(os.path.join(W6, base + "_run.json"), encoding="utf8"))
        data[arm] = ({(r["method"], int(r["n_cal"])): r for r in rows}, run, rows)
    get2, run2, rows2 = data["2s"]
    ns = sorted({int(r["n_cal"]) for r in rows2})
    N = run2["oracle_plan_cost"]                     # B1 makes one oracle call per pair
    R = rows2[0]["runs"]
    score = json.load(open(os.path.join(W6, "H13_scores.json"), encoding="utf8"))
    ref = score["same_movie_plan"]
    pi = score["opus_vs_gold"]["opus_pi"]

    # B2 uses no labels and has one plan; it must be the same in both arms for a shared row
    b2 = [data[a][0][("B2 fixed", n)] for a, _, _, _ in ARMS for n in ns]
    assert len({(r["violation_rate"], r["mean_cost_ratio"], r["oracle_fallback"]) for r in b2}) == 1, "B2 differs"
    # K = 16 is stated in the caption by its largest distance from K = 8
    k16 = max(abs(float(data[a][0][("PlanCert frontier K=16", n)]["mean_cost_ratio"])
                  - float(data[a][0][("PlanCert frontier K=8", n)]["mean_cost_ratio"])) for a, _, _, _ in ARMS for n in ns)
    k16_s = rnd(max(k16, 0.0005) if k16 > 0 else 0, 3)
    labels = ", ".join(f"${n / N:.2f}$" for n in ns)

    # Wilson note: upper bounds at 0 and 1 violations, then every arm and row with more than one violation in a cell
    count = lambda r: round(float(r["violation_rate"]) * int(r["runs"]))
    cells = [data[a][0][(m, n)] for a, _, _, _ in ARMS for m, _ in ROWS for n in ns]
    zero = sorted({rnd(r["wilson_hi"], 4) for r in cells if count(r) == 0})
    one = sorted({rnd(r["wilson_hi"], 3) for r in cells if count(r) == 1})
    note = r"Wilson 95\% intervals: upper bound $" + "$, $".join(zero) + r"$ at 0 violations"
    if one:
        note += r" and $" + "$, $".join(one) + r"$ at 1"
    for a, _, _, words in ARMS:
        get = data[a][0]
        parts = []
        for m, label in ROWS:
            if any(count(get[(m, n)]) > 1 for n in ns):
                short = label.split()[0] if label.startswith("B") else label.replace(r"\plancert{} ", "")
                parts.append(short + " " + ", ".join(
                    f"$[{rnd(get[(m, n)]['wilson_lo'], 3)},{rnd(get[(m, n)]['wilson_hi'], 3)}]$" for n in ns))
        if parts:
            note += "; " + words + r", by $n$: " + "; ".join(parts)
    note += "."

    L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
         r"\caption{W6 (one join over the Rotten Tomatoes reviews of four movies, $N=" + tex_int(N)
         + r"$ pairs, $25\%$ of them same-movie, $\pi=" + f"{pi:.3f}" + r"$), $\Tr=\Tp=0.9$, $\delta=0.1$, $R=" + R
         + r"$; both arms draw the same samples. Cell: violation rate / total cost (execution plus labels) as a "
         r"fraction of B1 / oracle-fallback rate. Labels alone cost " + labels
         + r"; the hindsight-optimal execution costs $" + f"{run2['hindsight_exec_cost_ratio']:.3f}"
         + r"$ with two stages and $" + f"{data['3s'][1]['hindsight_exec_cost_ratio']:.3f}"
         + r"$ with three. The same-movie rule runs the oracle on every same-movie pair and rejects the rest, with no "
         r"labels and no certificate; B2 is the same in both arms. \plancert{} $K=16$ is within $" + k16_s
         + r"$ of $K=8$ in every cell. " + note + r"}\label{tab:w6}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}l" + "c" * len(ns) + r"@{}}", r"\toprule",
         "Method & " + " & ".join(f"$n={n:,}$".replace(",", "{,}") for n in ns) + r" \\", r"\midrule"]
    rv = 0 if (ref["recall"] >= 0.9 and ref["precision"] >= 0.9) else 1
    L.append(r"Same-movie rule (no guarantee) & " + " & ".join(
        f"{fmt_v(rv)} / {rnd(ref['cost'], 2)} / 0" for _ in ns) + r" \\")
    L.append(r"B2 Fixed (no guarantee) & " + " & ".join(cell(data["2s"][0][("B2 fixed", n)]) for n in ns) + r" \\")
    for a, _, head, _ in ARMS:
        get, run, _ = data[a]
        L += [r"\midrule", r"\multicolumn{" + str(len(ns) + 1) + r"}{@{}l}{\emph{" + head + " ("
              + tex_int(run["grid_size"]) + r" plans)}} \\"]
        for m, label in ROWS:
            L.append(label + " & " + " & ".join(cell(get[(m, n)]) for n in ns) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    os.makedirs(os.path.join(RES, "tables"), exist_ok=True)
    with open(os.path.join(RES, "tables", "W6_table.tex"), "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote results/tables/W6_table.tex")


if __name__ == "__main__":
    main()

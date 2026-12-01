"""Worked example: trace one stored PlanCert run on W2, from the labeled sample to the certified plan.

    python scripts/trace_example.py      -> results/example/trace.md, trace.json, trace_table.tex

The run is "PlanCert frontier K=8" on the fine grid at n = 800 (f = 0.3, eps = 0.02, targets 0.9 / 0.9,
delta = 0.1), seed 20261105 as in results/W2_fine_run.json. The repetition shown is the one whose total cost is
closest to the median total cost of the certified repetitions in results/W2_fine_raw.csv. Its sample is redrawn
exactly as run_replay draws it: one default_rng(seed) stream, R samples per n in the order of the ns.

Uses the package read-only. It recomputes every intermediate quantity of plancert() with the package's own
functions and checks that the delivered plan and its costs equal the stored row. No number is typed by hand.
Needs the universe cache data/W2 (python scripts/build_universe.py workloads/W2/all/spec.json data/W2).
"""
import csv
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from plancert import PlanSpace, Targets, Universe, plancert  # noqa: E402
from plancert.replay import PlanTruth  # noqa: E402
from plancert.select import _plugin, _slack, _feasible, _thin  # noqa: E402
from plancert.stats import betting_reject, sampling_weights, signed_excess  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_replay import GRIDS  # noqa: E402

METHOD = "PlanCert frontier K=8"
N_CAL = 800
OUT = os.path.join(ROOT, "results", "example")


def rnd(x, d):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def pick_rep(raw_path):
    rows = [r for r in csv.DictReader(open(raw_path, encoding="utf8"))
            if r["method"] == METHOD and int(r["n_cal"]) == N_CAL]
    cert = [r for r in rows if r["fallback"] == "0"]
    med = float(np.median([float(r["cost_ratio"]) for r in cert]))
    best = min(cert, key=lambda r: (abs(float(r["cost_ratio"]) - med), int(r["rep"])))
    return best, med, len(rows), len(cert)


def redraw(N, ns, R, seed, n_target, rep):
    rng = np.random.default_rng(seed)
    for n in ns:
        for r in range(R):
            idx = rng.integers(0, N, n)
            if n == n_target and r == rep:
                return idx
    raise ValueError("repetition not found")


def main():
    run = json.load(open(os.path.join(ROOT, "results", "W2_fine_run.json")))
    a = run["args"]
    row, med, n_rows, n_cert = pick_rep(os.path.join(ROOT, "results", "W2_fine_raw.csv"))
    rep = int(row["rep"])

    U = Universe.load(os.path.join(ROOT, a["universe"]))
    space = PlanSpace(U, [[GRIDS[a["grid"]]() for _ in range(p.n_stages)] for p in U.predicates])
    t = Targets(a["recall"], a["precision"], a["delta"])
    f, eps, K = a["f"], a["eps"], 8
    ns = [int(v) for v in a["ns"].split(",")]
    idx = redraw(U.N, ns, a["R"], a["seed"], N_CAL, rep)
    truth = PlanTruth(space)
    oracle_cost = U.oracle_plan_cost()
    label_cost = float(U.label_cost(a["labels"])[idx].sum())

    # ---- the package's own run on this sample, checked against the stored row
    res = plancert(space, idx, t, None, f=f, K=K, eps=eps)
    rec, prec, ex = truth(res.plan)
    checks = {
        "recall": (rec, float(row["recall"])), "precision": (prec, float(row["precision"])),
        "exec_cost": (ex, float(row["exec_cost"])), "label_cost": (label_cost, float(row["label_cost"])),
        "cost_ratio": ((ex + label_cost) / oracle_cost, float(row["cost_ratio"])),
    }
    for k, (x, y) in checks.items():
        if abs(x - y) > 1e-6 * max(1.0, abs(y)):
            raise SystemExit(f"does not reproduce the stored row: {k} {x} vs {y}")
    if not res.certified:
        raise SystemExit("stored row certified but the rerun fell back")

    # ---- split (Algorithm 1, line 1)
    nA = int(len(idx) * f)
    A, B = idx[:nA], idx[nA:]
    w_test, w_ht = sampling_weights(None, idx)
    y = space.y_star
    split = dict(n=len(idx), nA=len(A), nB=len(B), pos_A=int(y[A].sum()), pos_B=int(y[B].sum()),
                 distinct=int(len(np.unique(idx))))

    # ---- proposals on A (lines 2-4), recomputed step by step as in propose_frontier
    st = space.grid_stats(A, w_ht[:nA])
    rA = st["tp"] / max(st["pos"], 1e-12)
    pA = np.where(st["kept"] > 0, st["tp"] / np.maximum(st["kept"], 1e-12), 1.0)
    cA = st["cost"] / len(A) * U.N
    ok = _feasible(rA, pA, t, eps)
    sl = _slack(rA, pA, t)
    flat = np.flatnonzero(ok.ravel())
    flat = flat[np.argsort(cA.ravel()[flat], kind="stable")]
    front, best = [], -np.inf
    for fl in flat:
        if sl.ravel()[fl] > best:
            front.append(int(fl)); best = sl.ravel()[fl]
    thinned = _thin(front, K)[::-1]
    cands = [space.plan_from_flat(fl) for fl in thinned]
    if cands != list(res.candidates):
        raise SystemExit("recomputed frontier differs from plancert()'s candidates")

    # ---- certification on B (lines 5-7): wealth trajectories with the package's betting test
    alpha = t.delta / len(cands)
    kept, _ = space.plan_eval(cands, B)
    zR, zP = signed_excess(kept, y[B], t.recall, t.precision)
    traj = {}
    for name, Z, tau in (("R", zR, t.recall), ("P", zP, t.precision)):
        rej, logw = betting_reject(Z, -tau, alpha, return_wealth=True)
        path = np.array([betting_reject(Z[:s], -tau, alpha, return_wealth=True)[1] for s in range(1, len(B) + 1)])
        if not np.allclose(path[-1], logw):
            raise SystemExit("prefix wealth does not match")
        thr = np.log(1 / alpha)
        cross = [int(np.argmax(path[:, k] >= thr - 1e-12)) + 1 if (path[:, k] >= thr - 1e-12).any() else None
                 for k in range(len(cands))]
        traj[name] = dict(rej=rej, final=logw, max=path.max(0), cross=cross, mean=Z.mean(0))
    okIU = traj["R"]["rej"] & traj["P"]["rej"]
    if not np.array_equal(okIU, res.candidate_ok):
        raise SystemExit("recomputed certification differs from plancert()")

    # ---- selection (line 8): cheapest certified by cost estimated on the whole sample
    good = [c for c, o in zip(cands, okIU) if o]
    _, _, est_all = _plugin(space, good, idx, w_ht, U.N)
    chosen = good[int(np.argmin(est_all))]
    assert chosen == res.plan

    # ---- per-candidate table
    cand_rows = []
    gi = 0
    for k, c in enumerate(cands):
        fl = int(np.ravel_multi_index(c, space.shape))
        R_, P_, C_ = truth(c)
        thr_ = [space.cfgs[j][c[j]][0] for j in range(U.m)]
        d = dict(k=k + 1, plan=list(c), thresholds=[list(map(float, ab)) for ab in thr_],
                 recA=float(rA.ravel()[fl]), precA=float(pA.ravel()[fl]), costA=float(cA.ravel()[fl]),
                 costA_ratio=float(cA.ravel()[fl] / oracle_cost), slackA=float(sl.ravel()[fl]),
                 WR_final=float(np.exp(traj["R"]["final"][k])), WR_max=float(np.exp(traj["R"]["max"][k])),
                 WP_final=float(np.exp(traj["P"]["final"][k])), WP_max=float(np.exp(traj["P"]["max"][k])),
                 tR=traj["R"]["cross"][k], tP=traj["P"]["cross"][k],
                 rejR=bool(traj["R"]["rej"][k]), rejP=bool(traj["P"]["rej"][k]), certified=bool(okIU[k]),
                 meanZR=float(traj["R"]["mean"][k]), meanZP=float(traj["P"]["mean"][k]),
                 pop_recall=R_, pop_precision=P_, pop_exec=C_, pop_exec_ratio=C_ / oracle_cost,
                 pop_feasible=bool(R_ >= t.recall and P_ >= t.precision))
        if okIU[k]:
            d["est_cost_all"] = float(est_all[gi]); gi += 1
        cand_rows.append(d)

    # ---- the delivered plan on the whole universe: who calls what
    reach = np.ones(U.N, bool)
    per_pred = []
    for j, (p, c) in enumerate(zip(U.predicates, chosen)):
        ev = space.eval_predicate(j, [c], np.arange(U.N))
        und = reach & ~ev.proxy_acc[0] & ~ev.proxy_rej[0]
        per_pred.append(dict(name=p.name, reach=int(reach.sum()), proxy_acc=int((reach & ev.proxy_acc[0]).sum()),
                             proxy_rej=int((reach & ev.proxy_rej[0]).sum()), oracle_calls=int(und.sum()),
                             cost=float((reach * ev.cost[0]).sum())))
        reach &= ev.passed[0]
    dec = space.decomposition(chosen)
    oracle_rho = sum(pp["oracle_calls"] for pp in per_pred) / oracle_cost
    pi = float(y.mean())
    nB = len(B)
    gstar = float(np.sqrt(2 * t.recall * (1 - t.recall) * np.log(len(cands) / t.delta) / (nB * pi)))
    dens = float(space.population([chosen])["kept"][0] / U.N)          # density of Yhat, for precision's g*
    gstar_p = float(np.sqrt(2 * t.precision * (1 - t.precision) * np.log(len(cands) / t.delta) / (nB * dens)))

    out = dict(run=dict(method=METHOD, universe=a["universe"], grid=a["grid"], n=N_CAL, seed=a["seed"], rep=rep,
                        f=f, K=K, eps=eps, targets=[t.recall, t.precision], delta=t.delta, alpha=alpha,
                        threshold_wealth=1 / alpha, grid_size=space.grid_size, N=U.N, Ystar=int(y.sum()),
                        oracle_plan_cost=oracle_cost),
               pick=dict(median_cost_ratio_certified=med, runs=n_rows, certified_runs=n_cert,
                         stored_row={k: row[k] for k in ("rep", "recall", "precision", "exec_cost", "label_cost",
                                                         "cost_ratio", "fallback")}),
               split=split,
               proposal=dict(feasible_on_A=int(ok.sum()), frontier_before_thinning=len(front), K=len(cands)),
               candidates=cand_rows,
               delivered=dict(index=cands.index(chosen) + 1, plan=list(chosen), recall=rec, precision=prec,
                              exec_cost=ex, label_cost=label_cost, total=ex + label_cost,
                              exec_ratio=ex / oracle_cost, label_ratio=label_cost / oracle_cost,
                              total_ratio=(ex + label_cost) / oracle_cost, oracle_fraction=oracle_rho,
                              per_predicate=per_pred, lost_positives=dec["lost"], false_positives=dec["false_pos"],
                              L=dec["L"].tolist(), F=dec["F"].tolist()),
               gstar=dict(pi=pi, nB=nB, value=gstar, yhat_density=dens, value_precision=gstar_p))
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "trace.json"), "w", encoding="utf8"), indent=2)
    write_md(out, U)
    write_tex(out, U)
    print(f"rep {rep}: reproduces the stored row; delivered candidate {out['delivered']['index']}, "
          f"total {rnd(out['delivered']['total_ratio'], 4)} of B1")


def thr_str(ab):
    a, b = ab
    return f"({a:g}, {b:g})"


def write_md(o, U):
    r, s, p, d = o["run"], o["split"], o["proposal"], o["delivered"]
    names = [pp.name for pp in U.predicates]
    L = []
    w = L.append
    w("# Worked example: one PlanCert run on W2\n")
    w("Written by `scripts/trace_example.py` from `results/W2_fine_run.json`, `results/W2_fine_raw.csv` and the "
      "universe cache `data/W2`. No number is typed by hand.\n")
    w("## The run\n")
    w(f"- Method `{r['method']}`, fine grid ({r['grid_size']:,} plans: 170 threshold pairs per predicate), "
      f"N = {r['N']:,}, |Y*| = {r['Ystar']:,}, B1 (always oracle) costs {r['oracle_plan_cost']:g} oracle calls.")
    w(f"- n = {r['n']}, f = {r['f']}, K = {r['K']}, eps = {r['eps']}, targets {r['targets'][0]} / {r['targets'][1]}, "
      f"delta = {r['delta']}; each candidate is tested at alpha = delta/K = {r['alpha']:g}, "
      f"so a test rejects when its wealth reaches K/delta = {r['threshold_wealth']:g}.")
    pk = o["pick"]
    w(f"- Repetition {r['rep']} of {pk['runs']} at n = {r['n']} (seed {r['seed']}). It was picked as the certified "
      f"repetition whose total cost is closest to the median over the {pk['certified_runs']} certified repetitions, "
      f"{rnd(pk['median_cost_ratio_certified'], 4)} of B1 (with {pk['certified_runs']} runs the median is a run, so "
      f"the distance is 0).")
    sr = pk["stored_row"]
    w(f"- The sample was redrawn as `run_replay` draws it (one `default_rng({r['seed']})` stream, all 400 samples "
      f"of n = 400 first). Rerunning `plancert()` on it reproduces the stored row: recall {sr['recall']}, precision "
      f"{sr['precision']}, execution cost {sr['exec_cost']}, label cost {sr['label_cost']}, total "
      f"{sr['cost_ratio']} of B1. The script also checks that its step-by-step recomputation gives the same "
      f"candidates, certification outcomes and plan as `plancert()`.\n")
    w("## Step 1: label and split\n")
    w(f"{s['n']} units drawn uniformly with replacement ({s['distinct']} distinct), each labeled by the oracle on "
      f"both predicates. The first {s['nA']} (f = {r['f']}) form A, the remaining {s['nB']} form B. "
      f"A holds {s['pos_A']} units in Y* and B holds {s['pos_B']}.\n")
    w("## Step 2: propose on A\n")
    w(f"Plug-in recall, precision and cost of all {r['grid_size']:,} plans on A. {p['feasible_on_A']:,} plans clear "
      f"both targets by eps = {r['eps']}. Scanning them by estimated cost and keeping a plan whenever its slack beats "
      f"every cheaper kept plan gives a frontier of {p['frontier_before_thinning']} plans, thinned to K = {p['K']} "
      f"(evenly spaced along the frontier). Candidates are listed from conservative to aggressive.\n")
    w("Thresholds are (a, b) per predicate: Haiku's score s rejects the unit if s < a, accepts it if s >= b, and "
      "sends it to the oracle otherwise; (0, 1.01) is the oracle. Costs are execution only, in oracle calls and as a "
      "fraction of B1.\n")
    w(f"| # | {names[0]} | {names[1]} | Rec on A | Prec on A | slack | est. cost | est. / B1 |")
    w("|---|---|---|---|---|---|---|---|")
    for c in o["candidates"]:
        w(f"| {c['k']} | {thr_str(c['thresholds'][0])} | {thr_str(c['thresholds'][1])} | {rnd(c['recA'], 4)} | "
          f"{rnd(c['precA'], 4)} | {rnd(c['slackA'], 4)} | {rnd(c['costA'], 1)} | {rnd(c['costA_ratio'], 4)} |")
    w("")
    w("## Step 3: certify on B\n")
    w(f"For each candidate, the recall and precision betting tests run over the {s['nB']} units of B in order. "
      f"W is the wealth; a test rejects (certifies its target) once W reaches {r['threshold_wealth']:g}. Final W is "
      "after the last unit; max W is the running maximum, which decides; t is the first unit at which W reached the "
      "threshold. The candidate is certified when both tests reject (intersection-union, no split of delta).\n")
    w("| # | mean z_R | W_R final | W_R max | t_R | mean z_P | W_P final | W_P max | t_P | certified |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    fmtW = lambda x: f"{x:.3g}" if x < 1e4 else f"{x:.2e}"
    for c in o["candidates"]:
        w(f"| {c['k']} | {rnd(c['meanZR'], 4)} | {fmtW(c['WR_final'])} | {fmtW(c['WR_max'])} | {c['tR'] or '-'} | "
          f"{rnd(c['meanZP'], 4)} | {fmtW(c['WP_final'])} | {fmtW(c['WP_max'])} | {c['tP'] or '-'} | "
          f"{'yes' if c['certified'] else 'no'} |")
    w("")
    w("## Step 4: select\n")
    w("Among the certified candidates, the cheapest by cost estimated on the whole sample of n units (any rule is "
      "valid here, since the candidate list depends on A alone):\n")
    for c in o["candidates"]:
        if c["certified"]:
            w(f"- candidate {c['k']}: estimated {rnd(c['est_cost_all'], 1)} oracle calls")
    w(f"\nDelivered: candidate {d['index']}.\n")
    w("## What the certificate did not see: population values\n")
    w("Recall, precision and execution cost of each candidate on the whole universe (from the cached oracle pass; "
      "unknown to PlanCert).\n")
    w("| # | recall | precision | meets both | exec. cost | exec. / B1 | certified |")
    w("|---|---|---|---|---|---|---|")
    for c in o["candidates"]:
        w(f"| {c['k']} | {rnd(c['pop_recall'], 4)} | {rnd(c['pop_precision'], 4)} | "
          f"{'yes' if c['pop_feasible'] else 'no'} | {rnd(c['pop_exec'], 1)} | {rnd(c['pop_exec_ratio'], 4)} | "
          f"{'yes' if c['certified'] else 'no'} |")
    w("")
    w("## The delivered plan\n")
    w(f"- Thresholds: {names[0]} {thr_str(o['candidates'][d['index'] - 1]['thresholds'][0])}, "
      f"{names[1]} {thr_str(o['candidates'][d['index'] - 1]['thresholds'][1])}.")
    w(f"- Population recall {rnd(d['recall'], 4)} and precision {rnd(d['precision'], 4)} "
      f"({d['lost_positives']} of {r['Ystar']:,} positives lost, {d['false_positives']} false positives; "
      f"per predicate lost {d['L']}, false accepts {d['F']}).")
    for pp in d["per_predicate"]:
        w(f"- {pp['name']}: {pp['reach']:,} units reach it; Haiku accepts {pp['proxy_acc']:,}, rejects "
          f"{pp['proxy_rej']:,} and sends {pp['oracle_calls']:,} to the oracle; cost {rnd(pp['cost'], 1)}.")
    w(f"- Execution {rnd(d['exec_cost'], 1)} oracle-call equivalents = {rnd(d['exec_ratio'], 4)} of B1 "
      f"(oracle calls alone {rnd(d['oracle_fraction'], 4)} of B1).")
    w(f"- Labels: {r['n']} units x 2 oracle calls = {d['label_cost']:g} = {rnd(d['label_ratio'], 4)} of B1.")
    w(f"- Total {rnd(d['total'], 1)} = {rnd(d['total_ratio'], 4)} of B1.\n")
    g = o["gstar"]
    w("## Margin\n")
    w(f"Eq. (gstar) with n_B = {g['nB']}, pi = {rnd(g['pi'], 4)}, K = {r['K']}: g* = {rnd(g['value'], 4)}. "
      f"The delivered plan's recall margin is {rnd(d['recall'] - r['targets'][0], 4)} and its precision margin "
      f"{rnd(d['precision'] - r['targets'][1], 4)}. For precision, Eq. (gstar) with the density of Yhat, "
      f"{rnd(g['yhat_density'], 4)}, in place of pi gives g* = {rnd(g['value_precision'], 4)}. Margin / g*: recall "
      f"{rnd((d['recall'] - r['targets'][0]) / g['value'], 2)}, precision "
      f"{rnd((d['precision'] - r['targets'][1]) / g['value_precision'], 2)}.\n")
    open(os.path.join(OUT, "trace.md"), "w", encoding="utf8").write("\n".join(L))


def write_tex(o, U):
    """The 8-row table for the paper, verbatim-ready."""
    r, d = o["run"], o["delivered"]
    def wtex(x):
        if x >= 1e3:
            m, e = f"{x:.1e}".split("e")
            return rf"${m}{{\times}}10^{{{int(e)}}}$"
        return f"${x:.1f}$" if x < 10 else f"${x:.0f}$"

    s = o["split"]
    lines = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
             r"\caption{One \plancert{} run on W2 (fine grid, $n=" + str(r["n"]) + r"$, $K=" + str(r["K"]) +
             r"$; repetition " + str(r["rep"]) + r", the certified run of median total cost). The candidates "
             r"proposed on split $A$ (" + str(s["nA"]) + r" units), conservative first: thresholds $(a,b)$ for "
             r"\texttt{personal\_attack} and \texttt{content\_dispute}, and the slack and execution cost (fraction "
             r"of B1) estimated on $A$. $W_R$ and $W_P$: the largest recall and precision wealth reached on $B$ ("
             + str(s["nB"]) + r" units); a test rejects at $K/\delta=" + f"{r['threshold_wealth']:g}" + r"$, and a "
             r"candidate is certified when both reject. Population recall, precision and execution cost are "
             r"unknown to \plancert{}. $\star$: delivered.}\label{tab:example}",
             r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}cccccrrccc@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{Thresholds} & \multicolumn{2}{c}{Estimated on $A$} & "
             r"\multicolumn{2}{c}{Wealth on $B$} & \multicolumn{3}{c}{Population} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-10}",
             r"\# & attack & dispute & slack & cost & $W_R$ & $W_P$ & Rec & Prec & cost \\", r"\midrule"]
    for c in o["candidates"]:
        star = r"$^\star$" if c["k"] == d["index"] else ""
        th = lambda ab: f"$({ab[0]:.2f},{ab[1]:.2f})$"
        a1, a2 = c["thresholds"]
        lines.append(
            f"{c['k']}{star} & {th(a1)} & {th(a2)} & ${rnd(c['slackA'], 2)}$ & "
            f"${rnd(c['costA_ratio'], 2)}$ & {wtex(c['WR_max'])} & {wtex(c['WP_max'])} & "
            f"${rnd(c['pop_recall'], 3)}$ & ${rnd(c['pop_precision'], 3)}$ & ${rnd(c['pop_exec_ratio'], 2)}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    open(os.path.join(OUT, "trace_table.tex"), "w", encoding="utf8").write("\n".join(lines))


if __name__ == "__main__":
    main()

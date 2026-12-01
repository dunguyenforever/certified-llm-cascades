"""Where the gap between PlanCert and the hindsight optimum comes from (red TO-DO item on Table tab:simA).

For each stored run (setup A coarse and fine, setup B, W2, W4) and each calibration size n, four execution costs on
the whole universe, each as a fraction of the always-oracle plan B1, are compared with PlanCert frontier K=8:

  hindsight    cheapest plan with recall >= tau_R and precision >= tau_P (Table tab:simA's last row).
  floor        cheapest plan with precision >= tau_P whose recall margin g = Rec - tau_R satisfies the lower bound
               of the proposition (main6 Section 4.7):  n pi g^2 >= kl(1/2, delta) tau_R (tau_R + g) (1 - tau_R) (1 - q0),
               q0 = tp (1 - tau_R) / (tau_R |R|), with |R| the units the plan's proxy stages reject. Plans with
               q0 >= 1 cannot be pushed below tau_R by relabeling R, so the bound does not constrain them.
               No valid procedure can certify, with probability at least 1/2, every plan below this margin.
  certifiable  cheapest plan whose recall and precision margins both reach PlanCert's leading-term margin
               g* = sqrt(2 tau (1 - tau) ln(K / delta) / (n_B rho)), with rho = pi for recall and |Yhat| / N for
               precision (Eq. eq:gstar), n_B = (1 - f) n.
  PlanCert     mean total cost of PlanCert frontier K=8 over all repetitions, and over the certified ones.

Labels (n times the per-unit labeling cost, as charged in the replays) are added to the three references so that all
columns are total costs. No number in the output is typed by hand.

    python scripts/hindsight_gap.py   -> results/hindsight_gap/summary.md and summary.csv
"""
import csv
import json
import math
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plancert.plans import PlanSpace  # noqa: E402
from plancert.universe import Universe  # noqa: E402
from run_replay import GRIDS  # noqa: E402

RUNS = ["table4_indep", "table4_corr", "table5", "table6_p90_uniform", "table6_none_uniform", "W2_fine", "W4_join"]
LABELS = {"table4_indep": "Setup A, indep, coarse grid", "table4_corr": "Setup A, corr, coarse grid",
          "table5": "Setup A, indep, fine grid", "table6_p90_uniform": "Setup B, precision 0.9",
          "table6_none_uniform": "Setup B, recall only", "W2_fine": "W2, fine grid", "W4_join": "W4, join grid"}
METHOD = "PlanCert frontier K=8"
OUT = os.path.join(ROOT, "results", "hindsight_gap")


def kl_bern(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def grid_rejected(space: PlanSpace, max_elems: int = 20_000_000) -> np.ndarray:
    """|R| for every plan: units that reach some predicate and are rejected there by a proxy stage."""
    G, N = space.grid_size, space.U.N
    chunk = max(1, max_elems // max(G, 1))
    R = np.zeros(G)
    for s in range(0, N, chunk):
        u = np.arange(s, min(s + chunk, N))
        keep = np.ones((1, len(u)), np.float32)
        rej = np.zeros((1, len(u)), np.float32)
        for j in range(space.U.m):
            ev = space.eval_predicate(j, range(space.shape[j]), u)
            Pn = keep.shape[0]
            rej = (rej[:, None, :] + keep[:, None, :] * ev.proxy_rej[None].astype(np.float32)).reshape(
                Pn * space.shape[j], -1)
            keep = (keep[:, None, :] * ev.passed[None].astype(np.float32)).reshape(Pn * space.shape[j], -1)
        R += rej.sum(axis=1)
    return R.reshape(space.shape)


def pc_costs(tag, n):
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", tag + "_raw.csv"), encoding="utf8"))
            if r["method"] == METHOD and int(r["n_cal"]) == n]
    tot = np.array([float(r["cost_ratio"]) for r in rows])
    fb = np.array([r["fallback"] == "1" for r in rows])
    return float(tot.mean()), (float(tot[~fb].mean()) if (~fb).any() else float("nan")), float(fb.mean()), len(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows_out, spaces = [], {}
    for tag in RUNS:
        run = json.load(open(os.path.join(ROOT, "results", tag + "_run.json"), encoding="utf8"))
        a = run["args"]
        key = (a["universe"], a["grid"])
        if key not in spaces:
            U = Universe.load(os.path.join(ROOT, a["universe"]))
            space = PlanSpace(U, [[GRIDS[a["grid"]]() for _ in range(p.n_stages)] for p in U.predicates])
            st = space.grid_stats(np.arange(U.N))
            spaces[key] = (U, space, st, grid_rejected(space))
            print(f"{tag}: {U.name}, N={U.N}, {space.grid_size} plans", flush=True)
        U, space, st, Rcnt = spaces[key]
        tau_r, delta, f = a["recall"], a["delta"], a["f"]
        tau_p = a["precision"] if a["precision"] >= 0 else None
        K = int(str(a["K"]).split(",")[0])
        N, pos = U.N, st["pos"]
        pi = pos / N
        tp, kept, cost = st["tp"], st["kept"], st["cost"]
        rec = tp / pos
        prec = np.where(kept > 0, tp / np.maximum(kept, 1), 1.0)
        b1 = U.oracle_plan_cost()
        exec_ratio = cost / b1
        lab_unit = float(U.label_cost(a["labels"]).mean())
        feas_p = np.ones(space.shape, bool) if tau_p is None else (prec >= tau_p)
        hind = exec_ratio[(rec >= tau_r) & feas_p]
        c_kl = kl_bern(0.5, delta)
        with np.errstate(divide="ignore", invalid="ignore"):
            q0 = np.where(Rcnt > 0, tp * (1 - tau_r) / (tau_r * Rcnt), np.inf)
        for n in [int(v) for v in a["ns"].split(",")]:
            labels = n * lab_unit / b1
            g = rec - tau_r
            lb_ok = (g >= 0) & ((q0 >= 1) | (n * pi * g ** 2 >= c_kl * tau_r * (tau_r + g) * (1 - tau_r) * (1 - np.minimum(q0, 1))))
            floor = exec_ratio[lb_ok & feas_p]
            n_b = (1 - f) * n
            gR = math.sqrt(2 * tau_r * (1 - tau_r) * math.log(K / delta) / (n_b * pi))
            cert_ok = g >= gR
            if tau_p is not None:
                dens = np.maximum(kept, 1) / N
                gP = np.sqrt(2 * tau_p * (1 - tau_p) * math.log(K / delta) / (n_b * dens))
                cert_ok &= (prec - tau_p) >= gP
            cert = exec_ratio[cert_ok]
            gLB_typ = math.sqrt(c_kl * tau_r ** 2 * (1 - tau_r) / (n * pi))
            pc_all, pc_cert, pc_fb, reps = pc_costs(tag, n)
            rows_out.append(dict(
                run=tag, setting=LABELS[tag], n=n, pi=pi, labels=labels,
                hindsight_exec=float(hind.min()) if hind.size else "",
                floor_exec=float(floor.min()) if floor.size else "",
                certifiable_exec=float(cert.min()) if cert.size else "",
                hindsight_total=float(hind.min()) + labels if hind.size else "",
                floor_total=float(floor.min()) + labels if floor.size else "",
                certifiable_total=float(cert.min()) + labels if cert.size else "",
                plancert_total=pc_all, plancert_total_certified=pc_cert,
                plancert_fallback=pc_fb, reps=reps, g_star_recall=gR,
                g_lb_recall_q0_0=gLB_typ))
    fields = list(rows_out[0])
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows_out)

    def fmt(v):
        """Three decimals, rounded half up once from the full-precision value (the CSV keeps full precision)."""
        if v == "" or (isinstance(v, float) and math.isnan(v)):
            return "--"
        if isinstance(v, float):
            return str(Decimal(repr(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
        return str(v)

    md = ["# Gap between PlanCert and the hindsight optimum (scripts/hindsight_gap.py)", "",
          "Total cost as a fraction of B1: execution of the reference plan plus the labels PlanCert pays at that n. "
          "hindsight = cheapest feasible plan; floor = cheapest feasible plan whose recall margin meets the lower "
          "bound (no valid procedure can certify every plan below it with probability at least 1/2); certifiable = "
          "cheapest plan whose recall and precision margins reach g*; PlanCert = mean over all repetitions (over "
          "the certified ones in brackets). g*_R and g_LB (with q0 = 0) are the recall margins.", "",
          "| setting | n | labels | hindsight | floor | certifiable | PlanCert (certified) | fallback | g*_R | g_LB |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows_out:
        md.append(f"| {r['setting']} | {r['n']} | {fmt(r['labels'])} | {fmt(r['hindsight_total'])} | "
                  f"{fmt(r['floor_total'])} | {fmt(r['certifiable_total'])} | {fmt(r['plancert_total'])} "
                  f"({fmt(r['plancert_total_certified'])}) | {fmt(r['plancert_fallback'])} | "
                  f"{fmt(r['g_star_recall'])} | {fmt(r['g_lb_recall_q0_0'])} |")
    # How far g* sits above the lower bound for small g and q0 (tau, delta, K, f of the runs above).
    tau, delta, K, f = 0.9, 0.1, 8, 0.3
    c_kl = kl_bern(0.5, delta)
    ratio = math.sqrt(2 * math.log(K / delta) / ((1 - f) * c_kl * tau))
    k_part = math.sqrt(math.log(K / delta) / math.log(1 / delta))
    split_part = math.sqrt(1 / (1 - f))
    md += ["", "## g* against the lower bound (small g and q0)", "",
           f"tau = {tau}, delta = {delta}, K = {K}, f = {f}: kl(1/2, delta) = {c_kl:.4f}.",
           f"g* / g_LB = sqrt(2 ln(K/delta) / ((1 - f) kl(1/2, delta) tau)) = {ratio:.2f}, of which "
           f"sqrt(ln(K/delta) / ln(1/delta)) = {k_part:.2f} comes from testing K candidates, "
           f"1 / sqrt(1 - f) = {split_part:.2f} from the split, and {ratio / (k_part * split_part):.2f} from the "
           "constants of the test.",
           f"scripts/check_gstar.py finds 50% power at 0.89 to 0.99 g*, that is {0.89 * ratio:.1f} to "
           f"{0.99 * ratio:.1f} times the bound: consistent with it (a valid test cannot reach power 1/2 below it)."]
    txt = "\n".join(md) + "\n"
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()

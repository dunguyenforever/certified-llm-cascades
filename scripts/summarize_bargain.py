"""Summarize experiment #8: BARGAIN's released library beside B4 (and PlanCert K=8, for context).

    python scripts/summarize_bargain.py

Reads results/bargain/bargain_raw.csv (scripts/run_bargain.py), B4 and PlanCert on W4 from results/W4_join_raw.csv
(the paper's replay, seed 20261105) and on each W2 filter alone from results/bargain/b4_W2_<filter>_raw.csv
(scripts/replay_b4_single_filter.py). Writes results/bargain/summary.csv and results/bargain/summary_tables.md.
Also checks that the labels and scores the adapter reads from workloads/ equal the replay universes in data/.
"""
import csv
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "bargain")
sys.path.insert(0, ROOT)

TARGET = 0.9
WL_NAMES = {"W4": "W4 join", "W2_personal_attack": "W2 personal_attack alone",
            "W2_content_dispute": "W2 content_dispute alone"}
REPLAY = {"W4": (os.path.join(RES, "W4_join_raw.csv"), None),
          "W2_personal_attack": (os.path.join(OUT, "b4_W2_personal_attack_raw.csv"), None),
          "W2_content_dispute": (os.path.join(OUT, "b4_W2_content_dispute_raw.csv"), None)}
NS = {"W4": (1800, 7200, 14400), "W2_personal_attack": (400, 800, 1600), "W2_content_dispute": (400, 800, 1600)}
N_UNITS = {"W4": 90000, "W2_personal_attack": 4176, "W2_content_dispute": 4176}
GUARANTEE = {"BARGAIN_PR": "recall and precision", "BARGAIN_P": "precision", "BARGAIN_R": "recall",
             "BARGAIN_A": "accuracy", "B4 even split": "recall and precision",
             "PlanCert frontier K=8": "recall and precision"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def boot_diff(a, b, B=10000, seed=0):
    """Unpaired percentile bootstrap 95% interval for mean(a) - mean(b) (independent runs)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, len(a), (B, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (B, len(b)))].mean(1)
    lo, hi = np.quantile(da - db, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def load_bargain():
    rows = list(csv.DictReader(open(os.path.join(OUT, "bargain_raw.csv"), encoding="utf8")))
    # run_bargain.py writes rows in the order its workers finish, and the bootstrap below resamples rows by position
    rows.sort(key=lambda r: (r["workload"], r["method"], r["budget"], int(r["seed"])))
    cells = defaultdict(list)
    for r in rows:
        cells[(r["workload"], r["method"], r["budget"])].append(r)
    return cells


def load_replay(wl):
    path = REPLAY[wl][0]
    if not os.path.exists(path):
        return {}
    cells = defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf8")):
        if r["method"] in ("B4 even split", "PlanCert frontier K=8"):
            cells[(r["method"], int(r["n_cal"]))].append(r)
    return cells


def cell_bargain(wl, method, budget, rows):
    R = len(rows)
    f = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    v = int(f("own_violated").sum()); lo, hi = wilson(v, R)
    jm = f("joint_met")
    d = dict(workload=wl, method=method, n=budget or "adaptive", runs=R, guarantee=GUARANTEE[method],
             own_violation=v / R, own_viol_lo=lo, own_viol_hi=hi,
             recall_mean=f("recall").mean(), recall_p10=np.quantile(f("recall"), 0.1),
             precision_mean=f("precision").mean(), precision_p10=np.quantile(f("precision"), 0.1),
             accuracy_mean=f("accuracy").mean(), joint_met=jm.mean(),
             cost_mean=f("cost_ratio").mean(), cost_sd=f("cost_ratio").std(),
             labels_mean=f("labels").mean(), labels_sd=f("labels").std(), labels_min=f("labels").min(),
             labels_max=f("labels").max(), exec_calls_mean=f("exec_calls").mean(),
             oracle_calls_mean=f("oracle_calls").mean(), fallback="")
    if method == "BARGAIN_PR":
        # Every record of [t_R, t_P) is labeled (phase 3 labels whatever the window left), so the calls beyond the
        # oracle band are the certificate's overhead; the band's labels are the cascade's own execution.
        over = f("oracle_calls") - (f("t_P") - f("t_R"))
        d.update(pr_reject=f("pr_reject_share").mean(), pr_oracle=f("pr_oracle_share").mean(),
                 pr_accept=f("pr_accept_share").mean(), pr_accept_any=(f("pr_accept_share") > 0).mean(),
                 pr_overhead_mean=over.mean(), pr_overhead_min=over.min(), pr_overhead_max=over.max(),
                 pr_overhead_share=over.mean() / N_UNITS[wl])
    if method == "BARGAIN_A":
        d.update(a_proxy=f("a_proxy_share").mean())
    return d


def cell_replay(wl, method, n, rows):
    R = len(rows)
    f = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    rec, prec = f("recall"), f("precision")
    viol = f("violated"); v = int(viol.sum()); lo, hi = wilson(v, R)
    return dict(workload=wl, method=method, n=n, runs=R, guarantee=GUARANTEE[method],
                own_violation=v / R, own_viol_lo=lo, own_viol_hi=hi,
                recall_mean=rec.mean(), recall_p10=np.quantile(rec, 0.1),
                precision_mean=prec.mean(), precision_p10=np.quantile(prec, 0.1), accuracy_mean="",
                joint_met=((rec >= TARGET) & (prec >= TARGET)).mean(),
                cost_mean=f("cost_ratio").mean(), cost_sd=f("cost_ratio").std(),
                labels_mean=f("label_cost").mean(), labels_sd=f("label_cost").std(),
                labels_min=f("label_cost").min(), labels_max=f("label_cost").max(),
                exec_calls_mean=f("exec_cost").mean(), oracle_calls_mean="", fallback=f("fallback").mean())


def check_data():
    """The adapter reads workloads/*.csv; the replays read data/W2 and data/W4. They must hold the same values."""
    import bargain_adapter as ba
    from plancert import Universe
    lines = []
    U2 = Universe.load(os.path.join(ROOT, "data", "W2")); U4 = Universe.load(os.path.join(ROOT, "data", "W4"))
    for wl, (U, j) in {"W2_personal_attack": (U2, 0), "W2_content_dispute": (U2, 1), "W4": (U4, 0)}.items():
        w = ba.Workload(wl)
        p = U.predicates[j]
        same_y = bool((p.oracle == w.y).all())
        dmax = float(np.abs(p.scores[:, 0].astype(float) - w.s).max())
        lines.append(f"{wl}: N={w.N}, positives={int(w.y.sum())} ({w.y.mean():.3f}); labels identical to "
                     f"data/{'W4' if wl == 'W4' else 'W2'} predicate {p.name}: {same_y}; max score difference "
                     f"{dmax:.2e} (float32 storage)")
    return lines


def fmt(x, nd=3):
    return "" if x == "" else f"{x:.{nd}f}"


def stage_cost(wl):
    import bargain_adapter as ba
    return float(ba.WORKLOADS[wl]["stage_cost"])


def region_lines(wl):
    """Where BARGAIN_PR's oracle calls fall, from scripts/bargain_pr_regions.py (re-runs of the same seeds)."""
    path = os.path.join(OUT, "bargain_pr_regions.csv")
    if not os.path.exists(path):
        return []
    rr = [r for r in csv.DictReader(open(path, encoding="utf8")) if r["workload"] == wl]
    if not rr:
        return []
    f = lambda k: np.array([float(r[k]) for r in rr])  # noqa: E731
    return [f"BARGAIN_PR re-run of {len(rr)} seeds (scripts/bargain_pr_regions.py): identical to the main run in "
            f"{int(f('matches_main_run').sum())} of {len(rr)}; oracle band fully labeled in "
            f"{int(f('region_fully_labeled').sum())} of {len(rr)}. Mean calls below t_R {f('calls_below_tR').mean():,.1f}, "
            f"inside the band {f('calls_oracle_region').mean():,.1f}, in the accept region {f('calls_accept_region').mean():,.1f}; "
            f"known negatives returned from the accept region {f('known_neg_accepted').mean():.2f} on average."]


def breakdown_table(wl, rows):
    """Where each certified method's cost goes, as shares of N (B1 = N oracle calls)."""
    N = N_UNITS[wl]; c = stage_cost(wl)
    L = [f"Cost breakdown (share of N; proxy cost {c:g} per record on every record):", "",
         "| Method | n | Fallback rate | Execution (oracle band + proxy) | Labels charged on top | Total / B1 | "
         "B4: saving if its labels were reused (bound) |", "|---|---|---|---|---|---|---|"]
    for d in rows:
        if d["method"] == "BARGAIN_PR":
            L.append(f"| BARGAIN_PR | none | 0 | {d['pr_oracle'] + c:.3f} | {d['pr_overhead_share']:.3f} | "
                     f"{d['cost_mean']:.3f} | |")
        elif d["method"] in ("B4 even split", "PlanCert frontier K=8"):
            ex = d["cost_mean"] - d["n"] / N
            reuse = ""
            if d["method"] == "B4 even split" and d["fallback"] == 0:
                reuse = f"{d['n'] / N * (ex - c):.3f}"    # expected sampled records inside its oracle band, per N
            L.append(f"| {d['method']} | {d['n']:,} | {d['fallback']:.3f} | {ex:.3f} | {d['n'] / N:.3f} | "
                     f"{d['cost_mean']:.3f} | {reuse} |")
    pr = [d for d in rows if d["method"] == "BARGAIN_PR"]
    if pr:
        p = pr[0]
        p_ex, p_lab = p["pr_oracle"] + c, p["pr_overhead_share"]
        L += ["", "Cost gap BARGAIN_PR minus B4, split into execution and labels (share of N, means; unpaired):", "",
              "| B4's n | B4 fallback rate | Execution: PR - B4 | Labels: PR - B4 | Total: PR - B4 |",
              "|---|---|---|---|---|"]
        for d in rows:
            if d["method"] == "B4 even split":
                ex = d["cost_mean"] - d["n"] / N
                L.append(f"| {d['n']:,} | {d['fallback']:.3f} | {p_ex - ex:+.3f} | {p_lab - d['n'] / N:+.3f} | "
                         f"{p['cost_mean'] - d['cost_mean']:+.3f} |")
    return L


def main():
    sys.path.insert(0, HERE)
    cells = load_bargain()
    out = []
    for wl in ("W4", "W2_personal_attack", "W2_content_dispute"):
        rep = load_replay(wl)
        for m in ("BARGAIN_PR", "BARGAIN_A"):
            if (wl, m, "") in cells:
                out.append(cell_bargain(wl, m, "", cells[(wl, m, "")]))
        for n in NS[wl]:
            for m in ("BARGAIN_R", "BARGAIN_P"):
                if (wl, m, str(n)) in cells:
                    out.append(cell_bargain(wl, m, n, cells[(wl, m, str(n))]))
            for m in ("B4 even split", "PlanCert frontier K=8"):
                if (m, n) in rep:
                    out.append(cell_replay(wl, m, n, rep[(m, n)]))
    keys = []
    for d in out:
        keys += [k for k in d if k not in keys]
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for d in out:
            w.writerow({k: (round(v, 5) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()})

    L = ["# Experiment #8 tables (generated by scripts/summarize_bargain.py)", ""]
    L.append("Data check (adapter input vs replay universes):")
    L += [f"- {s}" for s in check_data()]
    L.append("")
    for wl in ("W4", "W2_personal_attack", "W2_content_dispute"):
        rows = [d for d in out if d["workload"] == wl]
        if not rows:
            continue
        L.append(f"## {WL_NAMES[wl]} (N = {N_UNITS[wl]:,})")
        L.append("")
        L.append("| Method | n (labels budget) | Own guarantee | Own violation [Wilson 95%] | Recall mean (p10) | "
                 "Precision mean (p10) | Joint 0.9/0.9 met | Cost / B1 mean (sd) | Labels mean [min, max] |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for d in rows:
            L.append(f"| {d['method']} | {d['n'] if d['n'] != 'adaptive' else 'none (adaptive)'} | {d['guarantee']} | "
                     f"{d['own_violation']:.3f} [{d['own_viol_lo']:.3f}, {d['own_viol_hi']:.3f}] | "
                     f"{d['recall_mean']:.3f} ({d['recall_p10']:.3f}) | {d['precision_mean']:.3f} ({d['precision_p10']:.3f}) | "
                     f"{d['joint_met']:.3f} | {d['cost_mean']:.3f} ({d['cost_sd']:.3f}) | "
                     f"{d['labels_mean']:,.0f} [{d['labels_min']:,.0f}, {d['labels_max']:,.0f}] |")
        L.append("")
        pr = [d for d in rows if d["method"] == "BARGAIN_PR"]
        if pr:
            d = pr[0]
            L.append(f"BARGAIN_PR regions (mean share of N): rejected {d['pr_reject']:.3f}, oracle {d['pr_oracle']:.3f}, "
                     f"accepted by proxy {d['pr_accept']:.3f} (accept region non-empty in {d['pr_accept_any']:.3f} of runs). "
                     f"Its 'labels' are all its oracle calls: the window had already labeled every record of [t_R, t_P) "
                     f"when t_P was fixed, so the final pass made {d['exec_calls_mean']:.1f} calls on average. Calls "
                     f"outside the oracle band (the certificate's overhead): mean {d['pr_overhead_mean']:,.0f} "
                     f"({d['pr_overhead_share']:.4f} of N), range [{d['pr_overhead_min']:,.0f}, {d['pr_overhead_max']:,.0f}].")
            L += region_lines(wl)
        a = [d for d in rows if d["method"] == "BARGAIN_A"]
        if a:
            L.append(f"BARGAIN_A: proxy answers {a[0]['a_proxy']:.3f} of records on average; mean accuracy "
                     f"{a[0]['accuracy_mean']:.3f}.")
        # unpaired cost differences BARGAIN_PR - B4 (and - PlanCert) at each n
        if pr and (wl, "BARGAIN_PR", "") in cells:
            prc = [float(r["cost_ratio"]) for r in cells[(wl, "BARGAIN_PR", "")]]
            rep = load_replay(wl)
            for m in ("B4 even split", "PlanCert frontier K=8"):
                parts = []
                for n in NS[wl]:
                    if (m, n) in rep:
                        dm, lo, hi = boot_diff(prc, [float(r["cost_ratio"]) for r in rep[(m, n)]])
                        parts.append(f"n={n:,}: {dm:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                if parts:
                    L.append(f"Cost of BARGAIN_PR minus {m} (fraction of B1, unpaired bootstrap 95%): " + "; ".join(parts) + ".")
        L.append("")
        L += breakdown_table(wl, rows)
        L.append("")
    with open(os.path.join(OUT, "summary_tables.md"), "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

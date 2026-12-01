"""Score H11 (amendments/2026-11-27_gpt_proxy.md): W2 with an OpenAI proxy, Opus as the oracle.

    python -I results/gpt_proxy/score.py      # writes results/gpt_proxy/scores.txt and summary.md

Reads data/W2_gptproxy and data/W2 (the Haiku universe of tab:w2), results/gpt_proxy/W2_gptproxy_fine_* and
results/W2_fine_* (the frozen Haiku replay, same seed, n and R). Both replays draw the same calibration samples per
(n, rep) (common random numbers, same N and unit order), so their costs are compared paired over repetitions;
intervals are percentile bootstraps, 10^4 resamples, seed 20261105, as in scripts/score_w2.py.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plancert import Universe  # noqa: E402
from plancert.replay import paired_bootstrap, wilson  # noqa: E402
from make_w2_h7h8 import auc  # noqa: E402

NS, BOUND, TAU, B, SEED = [400, 800, 1600], 0.130, 0.9, 10_000, 20261105
PC = "PlanCert frontier K=8"
METHODS = ["B1 oracle", "B2 fixed", "B4 even split", "B6 posterior", "B7 grid LTT", PC, "PlanCert frontier K=16"]
NEW, OLD = os.path.join(HERE, "W2_gptproxy_fine"), os.path.join(ROOT, "results", "W2_fine")


def summary(base):
    with open(base + "_summary.csv", encoding="utf8") as f:
        return {(int(r["n_cal"]), r["method"]): r for r in csv.DictReader(f)}


def raw(base):
    with open(base + "_raw.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def costs(rows, m, n):
    rs = sorted((r for r in rows if r["method"] == m and int(r["n_cal"]) == n), key=lambda r: int(r["rep"]))
    return np.array([float(r["cost_ratio"]) for r in rs])


def main():
    out = []
    say = out.append
    G, H = Universe.load(os.path.join(ROOT, "data", "W2_gptproxy")), Universe.load(os.path.join(ROOT, "data", "W2"))
    notes = G.meta.get("notes", {})
    say(f"== H11 (H10 in the amendment): W2 with proxy {notes.get('proxy_model')} (oracle {notes.get('oracle_model')}) ==")
    say(f"N {G.N} (Haiku universe {H.N}); dropped units {len(notes.get('dropped_units_without_score') or [])}; "
        f"mean $ per call {notes.get('mean_cost_per_call_usd')}; stage cost {G.predicates[0].stage_costs[0]:.6f} "
        f"(Haiku {H.predicates[0].stage_costs[0]:.6f})")
    same_units = G.N == H.N
    for pg, ph in zip(G.predicates, H.predicates):
        same = same_units and bool((pg.oracle == ph.oracle).all())
        say(f"{pg.name}: AUC against Opus, new proxy {auc(pg.scores[:, 0], pg.oracle):.3f}, Haiku "
            f"{auc(ph.scores[:, 0], ph.oracle):.3f}; Opus labels identical to tab:w2: {same}")
    tol = 1e-6   # scores are confidences k/100 stored as float32, so 0.95 is stored as 0.94999999...
    for pg, ph in zip(G.predicates, H.predicates):   # how confident each proxy is (quoted in the H11 paragraph)
        sg, sh = pg.scores[:, 0].astype(float), ph.scores[:, 0].astype(float)
        say(f"{pg.name}: share of scores >= 0.95, new proxy {(sg >= 0.95 - tol).mean():.3f}, Haiku "
            f"{(sh >= 0.95 - tol).mean():.3f}; Opus positives among scores >= 0.8, new proxy "
            f"{pg.oracle[sg >= 0.8 - tol].mean():.3f}, Haiku {ph.oracle[sh >= 0.8 - tol].mean():.3f}")
    rn, ro = json.load(open(NEW + "_run.json", encoding="utf8")), json.load(open(OLD + "_run.json", encoding="utf8"))
    say(f"hindsight execution cost: new proxy {rn['hindsight_exec_cost_ratio']:.3f}, Haiku "
        f"{ro['hindsight_exec_cost_ratio']:.3f}; grid {rn['grid_size']} plans")
    S, SO, R, RO = summary(NEW), summary(OLD), raw(NEW), raw(OLD)
    ok = True
    md = ["# W2 with an OpenAI proxy (H11; named H10 in the amendment)", "", "\n".join(out), "",
          "| method | n | viol [Wilson] | cost | fallback | Haiku (tab:w2): viol / cost / fallback | "
          "cost diff vs Haiku [95% CI] |", "|---|---|---|---|---|---|---|"]
    say("")
    say("violation [Wilson] / cost / fallback; Haiku (tab:w2) in brackets; paired cost difference new - Haiku")
    for n in NS:
        for m in METHODS:
            r, o = S.get((n, m)), SO.get((n, m))
            if r is None:
                continue
            runs = int(r["runs"])
            k = round(float(r["violation_rate"]) * runs)
            lo, hi = wilson(k, runs)
            v, c, fb = k / runs, float(r["mean_cost_ratio"]), float(r["oracle_fallback"])
            old = (f"{float(o['violation_rate']):.3f} / {float(o['mean_cost_ratio']):.3f} / "
                   f"{float(o['oracle_fallback']):.2f}") if o else "-"
            diff = "-"
            if o and same_units:
                d, dlo, dhi = paired_bootstrap(costs(R, m, n), costs(RO, m, n), B=B, seed=SEED)
                diff = f"{d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
            mis = [TAU - min(float(x["recall"]), float(x["precision"])) for x in R
                   if x["method"] == m and int(x["n_cal"]) == n and int(x["violated"]) == 1]
            miss = f"; misses median {np.median(mis):.4f} max {max(mis):.4f}" if mis else ""
            say(f"  n={n} {m}: {v:.3f} [{lo:.3f}, {hi:.3f}] / {c:.3f} / {fb:.2f}  (Haiku {old}); diff {diff}{miss}")
            md.append(f"| {m} | {n} | {v:.3f} [{lo:.3f}, {hi:.3f}] | {c:.3f} | {fb:.2f} | {old} | {diff} |")
            if m == PC and v > BOUND:
                ok = False
    for n in NS:   # PlanCert against the baselines with the new proxy, paired within the replay
        for m in ["B2 fixed", "B4 even split", "B6 posterior", "B7 grid LTT"]:
            d, dlo, dhi = paired_bootstrap(costs(R, PC, n), costs(R, m, n), B=B, seed=SEED)
            say(f"  n={n}: PlanCert K=8 - {m}: {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]")
            md.append(f"| PlanCert K=8 - {m} | {n} | | {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | | | |")
    verdict = f"H11 PlanCert K=8 violation <= {BOUND} at every n: {'PASS' if ok else 'FAIL'}"
    say(verdict)
    md += ["", verdict, "", "Sources: `results/gpt_proxy/W2_gptproxy_fine_{summary,raw,run}`, "
           "`results/W2_fine_{summary,raw,run}`, `data/W2_gptproxy` (from `workloads/W2/all_gptproxy`), `data/W2`."]
    with open(os.path.join(HERE, "scores.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(HERE, "summary.md"), "w", encoding="utf8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

"""Run the replay experiment on one cached universe.

    python scripts/run_replay.py data/synthA_indep --ns 400,800,1600 --R 400 --out results/synthA_indep

Writes <out>_raw.csv (one row per repetition and method, for paired bootstrap) and <out>_summary.csv.
Grids: one StageGrid per stage, `--grid coarse` (7 x 7 levels, as in Section 8) or `--grid fine` (0.05 steps).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402

from plancert import PlanSpace, StageGrid, Targets, Universe, baselines, plancert  # noqa: E402
from plancert.select import plancert_twofold  # noqa: E402
from plancert.replay import hindsight, run_replay, second_run_space  # noqa: E402

GRIDS = {
    "coarse": lambda: StageGrid([.1, .2, .3, .4, .5, .6], [.5, .6, .7, .8, .9, 1.0]),   # 48 pairs (setup A)
    "fine": lambda: StageGrid.uniform(0.7, 0.5, 0.05),                                  # 170 pairs (setup A fine)
    "join": lambda: StageGrid.uniform(0.6, 0.5, 0.05),                                  # 153 pairs (setup B)
}


def make_methods(K_list, f, eps, which):
    M = {}
    for name, fn in baselines.REGISTRY.items():
        M[name] = fn
    for K in K_list:
        M[f"PlanCert frontier K={K}"] = (lambda K: lambda s, i, t, q: plancert(s, i, t, q, f=f, K=K, eps=eps))(K)
        for test in ("hoeffding", "eb"):
            M[f"PlanCert frontier K={K} {test}"] = (lambda K, test: lambda s, i, t, q: plancert(
                s, i, t, q, f=f, K=K, eps=eps, test=test))(K, test)
    M["PlanCert path Bonferroni"] = lambda s, i, t, q: plancert(s, i, t, q, f=f, eps=eps, proposal="path", K=0)
    M["PlanCert fixed-seq IUT"] = lambda s, i, t, q: plancert(s, i, t, q, f=f, eps=eps, proposal="path",
                                                              multiplicity="fixed_sequence")
    M["PlanCert fixed-seq delta/2"] = lambda s, i, t, q: plancert(s, i, t, q, f=f, eps=eps, proposal="path",
                                                                  multiplicity="fixed_sequence", joint="split")
    M["PlanCert fixed-seq 2-fold"] = lambda s, i, t, q: plancert_twofold(s, i, t, q, eps=eps, proposal="path",
                                                                         multiplicity="fixed_sequence")
    if which:
        keep = [w.strip() for w in which.split(";")]
        M = {k: v for k, v in M.items() if k in keep}
        missing = set(keep) - set(M)
        if missing:
            raise SystemExit(f"unknown methods: {missing}; known: {list(make_methods(K_list, f, eps, None))}")
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("universe")
    ap.add_argument("--ns", default="400,800,1600")
    ap.add_argument("--R", type=int, default=400)
    ap.add_argument("--recall", type=float, default=0.9)
    ap.add_argument("--precision", type=float, default=0.9, help="negative value: recall-only")
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--grid", default="coarse", choices=list(GRIDS))
    ap.add_argument("--f", type=float, default=0.3)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--K", default="8,16")
    ap.add_argument("--methods", default=None, help="';'-separated subset of method names")
    ap.add_argument("--labels", default="all", choices=["all", "short"])
    ap.add_argument("--h8", action="store_true", help="also score violations against the second oracle run")
    ap.add_argument("--importance", action="store_true",
                    help="importance-sampled calibration, q ~ 0.3/N + 0.7 s^2 (first predicate, first stage), as in setup B")
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    U = Universe.load(a.universe)
    space = PlanSpace(U, [[GRIDS[a.grid]() for _ in range(p.n_stages)] for p in U.predicates])
    t = Targets(a.recall, a.precision if a.precision >= 0 else None, a.delta)
    methods = make_methods([int(k) for k in a.K.split(",")], a.f, a.eps, a.methods)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print(f"{U.name}: N={U.N}, m={U.m}, grid={space.shape} ({space.grid_size} plans), methods={list(methods)}", flush=True)
    extra = {"run2": second_run_space(space)} if a.h8 else None
    q = None
    if a.importance:
        s = U.predicates[0].scores[:, 0].astype(np.float64)
        q = 0.3 / U.N + 0.7 * s ** 2 / (s ** 2).sum()
        q /= q.sum()
    t0 = time.time()
    _, summary = run_replay(space, methods, [int(n) for n in a.ns.split(",")], a.R, t, a.seed, q=q,
                            label_mode=a.labels, extra_truth=extra, out_raw=a.out + "_raw.csv",
                            out_summary=a.out + "_summary.csv", workload=U.name)
    h = hindsight(space, t) if space.grid_size <= 200_000 else None
    with open(a.out + "_run.json", "w", encoding="utf8") as fh:
        json.dump(dict(args=vars(a), grid_size=space.grid_size, hindsight_exec_cost_ratio=h,
                       oracle_plan_cost=U.oracle_plan_cost(), seconds=round(time.time() - t0, 1)), fh, indent=2)
    for r in summary:
        print(r)
    print("hindsight best feasible execution cost / oracle:", h)


if __name__ == "__main__":
    main()

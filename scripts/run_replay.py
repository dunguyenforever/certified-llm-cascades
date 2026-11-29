"""Run the replay experiment on one cached universe.

    python scripts/run_replay.py data/synthA_indep --ns 400,800,1600 --R 400 --out results/synthA_indep

Writes <out>_raw.csv (one row per repetition and method, for paired bootstrap) and <out>_summary.csv.
Grids: one StageGrid per stage, `--grid coarse` (7 x 7 levels, as in Section 8) or `--grid fine` (0.05 steps).
A comma-separated list gives one grid per predicate, in execution order (e.g. `--grid three,join` for W5).
Within a predicate, a '+'-separated list gives one grid per proxy stage, in stage order (e.g. `--grid join+three`
for W6's MiniLM -> Haiku -> Opus cascade); a name without '+' is used for every stage, as before.
Labels: `--labels all` (default), `short`, or `rows` (one oracle call per distinct row for a predicate stored
with row groups, see plancert/universe.py).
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
    "three": lambda: StageGrid([.1, .2, .4], [.6, .8, .9]),   # 16 pairs per stage (H7 amendment, HYPOTHESES.md s.7)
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
    ap.add_argument("--grid", default="coarse", help=f"one of {list(GRIDS)}, or one per predicate, comma-separated")
    ap.add_argument("--f", type=float, default=0.3)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--K", default="8,16")
    ap.add_argument("--methods", default=None, help="';'-separated subset of method names")
    ap.add_argument("--labels", default="all", choices=["all", "short", "rows"])
    ap.add_argument("--h8", action="store_true", help="also score violations against the second oracle run")
    ap.add_argument("--importance", action="store_true",
                    help="importance-sampled calibration, q ~ 0.3/N + 0.7 s^2 (first predicate, first stage), as in setup B")
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--shard", default=None, help="k/K: run only repetitions g with g %% K == k (same draws as an "
                    "unsharded run); merge the shards with scripts/merge_shards.py")
    ap.add_argument("--log-plans", action="store_true", help="write the delivered plan in a raw column `plan`")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    U = Universe.load(a.universe)
    gnames = a.grid.split(",")
    if len(gnames) == 1:
        gnames = gnames * U.m
    if len(gnames) != U.m or any(g not in GRIDS for gn in gnames for g in gn.split("+")):
        raise SystemExit(f"--grid {a.grid}: need one of {list(GRIDS)}, or {U.m} of them comma-separated")

    def stage_grids(gn, p):
        parts = gn.split("+")
        if len(parts) == 1:
            parts = parts * p.n_stages
        if len(parts) != p.n_stages:
            raise SystemExit(f"--grid {gn}: predicate {p.name} has {p.n_stages} proxy stages")
        return [GRIDS[g]() for g in parts]
    space = PlanSpace(U, [stage_grids(g, p) for p, g in zip(U.predicates, gnames)])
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
    shard = tuple(int(v) for v in a.shard.split("/")) if a.shard else None
    t0 = time.time()
    _, summary = run_replay(space, methods, [int(n) for n in a.ns.split(",")], a.R, t, a.seed, q=q,
                            label_mode=a.labels, extra_truth=extra, out_raw=a.out + "_raw.csv",
                            out_summary=a.out + "_summary.csv", workload=U.name, shard=shard,
                            log_plans=a.log_plans)
    h = hindsight(space, t) if space.grid_size <= 200_000 and (shard is None or shard[0] == 0) else None
    with open(a.out + "_run.json", "w", encoding="utf8") as fh:
        args = {k: v for k, v in vars(a).items() if k != "log_plans" or v}   # older runs' args unchanged
        json.dump(dict(args=args, grid_size=space.grid_size, hindsight_exec_cost_ratio=h,
                       oracle_plan_cost=U.oracle_plan_cost(), seconds=round(time.time() - t0, 1)), fh, indent=2)
    for r in summary:
        print(r)
    print("hindsight best feasible execution cost / oracle:", h)


if __name__ == "__main__":
    main()

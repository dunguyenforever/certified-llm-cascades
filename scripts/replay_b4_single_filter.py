"""Replay B4 (and PlanCert K=8, for context) on each W2 filter alone: experiment #8, beside BARGAIN.

    python scripts/replay_b4_single_filter.py

Each filter of data/W2 becomes a one-predicate universe over all 4,176 conversations (no short-circuiting), with
the paper's W2 replay settings: fine grid (170 threshold pairs), n = 400, 800, 1600, R = 400, seed 20261105,
targets 0.9 / 0.9, delta 0.1. B4 with one operator is the Bonferroni betting test over the 170 configurations and
the recall and false-accept tests (level delta / 340), as in plancert.baselines.b4_even_split. Uses the shared
package unchanged; writes results/bargain/b4_W2_<filter>_{raw,summary}.csv and _run.json. No model calls.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from plancert import PlanSpace, Targets, Universe, baselines, plancert  # noqa: E402
from plancert.replay import hindsight, run_replay  # noqa: E402
from run_replay import GRIDS  # noqa: E402  (the paper's grids, unchanged)

ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "results", "bargain")


def main():
    U = Universe.load(os.path.join(ROOT, "data", "W2"))
    t = Targets(0.9, 0.9, 0.1)
    methods = {
        "B1 oracle": baselines.b1_oracle,
        "B4 even split": baselines.b4_even_split,
        "PlanCert frontier K=8": lambda s, i, tt, q: plancert(s, i, tt, q, f=0.3, K=8, eps=0.02),
    }
    os.makedirs(OUT, exist_ok=True)
    for j, p in enumerate(U.predicates):
        U1 = Universe(f"W2 {p.name} alone", [p], dict(U.meta, single_filter=p.name))
        space = PlanSpace(U1, [[GRIDS["fine"]()]])
        base = os.path.join(OUT, f"b4_W2_{p.name}")
        print(f"{U1.name}: N={U1.N}, |Y*|={int(U1.y_star().sum())}, grid={space.grid_size} plans", flush=True)
        t0 = time.time()
        _, summary = run_replay(space, methods, [400, 800, 1600], 400, t, 20261105, out_raw=base + "_raw.csv",
                                out_summary=base + "_summary.csv", workload=U1.name)
        h = hindsight(space, t)
        with open(base + "_run.json", "w", encoding="utf8") as fh:
            json.dump(dict(universe="data/W2", predicate=p.name, grid="fine", grid_size=space.grid_size,
                           ns=[400, 800, 1600], R=400, seed=20261105, recall=0.9, precision=0.9, delta=0.1,
                           methods=list(methods), hindsight_exec_cost_ratio=h,
                           oracle_plan_cost=U1.oracle_plan_cost(), seconds=round(time.time() - t0, 1)), fh, indent=2)
        for r in summary:
            print(r, flush=True)
        print("hindsight best feasible execution cost / oracle:", h, flush=True)


if __name__ == "__main__":
    main()

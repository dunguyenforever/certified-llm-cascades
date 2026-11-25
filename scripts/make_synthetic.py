"""Write synthetic universes in the cache format, so the whole pipeline runs before any model output exists.

    python scripts/make_synthetic.py setupA_indep data/synthA_indep
    python scripts/make_synthetic.py setupA_corr  data/synthA_corr
    python scripts/make_synthetic.py setupA_indep data/synthA_indep_weak --a1 3,2 --a2 2.6,1.8   # weaker proxy
    python scripts/make_synthetic.py setupB       data/synthB --N 1000000
    python scripts/make_synthetic.py threestage   data/synth3

setupA_* and setupB follow Section 8 (Beta scores given the oracle label). `threestage` adds a middle model to
setup A (for H7-style runs) and a second oracle run that flips 2% of labels (for H8-style runs).
All data are SYNTHETIC.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plancert import Predicate, Universe  # noqa: E402


def setup_a(rng, N, corr, a1=(4, 2), a2=(3, 1.6)):
    y1 = rng.random(N) < 0.5
    if corr:
        y2 = np.where(y1, rng.random(N) < 0.8, rng.random(N) < 0.2)
        d = 0.8 * rng.random(N)
    else:
        y2 = rng.random(N) < 0.5
        d = np.zeros(N)

    def score(y, a, b):
        raw = np.where(y, rng.beta(a, b, N), rng.beta(b, a, N))
        return 0.5 + (raw - 0.5) * (1 - d)
    return y1, y2, score(y1, *a1), score(y2, *a2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["setupA_indep", "setupA_corr", "setupB", "threestage"])
    ap.add_argument("out")
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--a1", default="4,2", help="setup A, filter 1: positives Beta(a,b), negatives Beta(b,a)")
    ap.add_argument("--a2", default="3,1.6", help="setup A, filter 2: positives Beta(a,b), negatives Beta(b,a)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.kind.startswith("setupA"):
        N = a.N or 100_000
        a1 = tuple(float(v) for v in a.a1.split(",")); a2 = tuple(float(v) for v in a.a2.split(","))
        y1, y2, s1, s2 = setup_a(rng, N, a.kind.endswith("corr"), a1, a2)
        U = Universe(a.kind, [Predicate("filter1", y1, s1, [0.0], 1.0), Predicate("filter2", y2, s2, [0.0], 1.0)],
                     meta=dict(synthetic=True, seed=a.seed, a1=a1, a2=a2, description="Section 8 setup A"))
    elif a.kind == "setupB":
        N = a.N or 1_000_000
        y = rng.random(N) < 0.005
        s = np.where(y, rng.beta(5, 3, N), rng.beta(1.5, 7, N))
        U = Universe("setupB", [Predicate("join", y, s, [0.0], 1.0)],
                     meta=dict(synthetic=True, seed=a.seed, description="Section 8 setup B (pairs)"))
    else:
        N = a.N or 50_000
        y1, y2, s1, s2 = setup_a(rng, N, False)
        # middle model: sharper scores, cost 0.2 of the oracle
        m1 = np.where(y1, rng.beta(8, 2, N), rng.beta(2, 8, N))
        m2 = np.where(y2, rng.beta(7, 2, N), rng.beta(2, 7, N))
        flip = lambda y: y ^ (rng.random(N) < 0.02)
        U = Universe("threestage", [
            Predicate("filter1", y1, np.c_[s1, m1], [0.0, 0.2], 1.0, oracle2=flip(y1)),
            Predicate("filter2", y2, np.c_[s2, m2], [0.0, 0.2], 1.0, oracle2=flip(y2))],
            meta=dict(synthetic=True, seed=a.seed, description="setup A plus a middle model and a second oracle run"))
    U.save(a.out)
    print(f"wrote {a.out}: N={U.N}, predicates={[p.name for p in U.predicates]}, |Y*|={int(U.y_star().sum())}")


if __name__ == "__main__":
    main()

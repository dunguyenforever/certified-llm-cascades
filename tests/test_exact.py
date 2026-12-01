"""Deterministic checks: the twelve-unit example (sim/toy_example.py), Proposition 4.1, Proposition 5.1, Section 4.1 weights, plan evaluation."""
import os
import tempfile

import numpy as np

from helpers import space_for, synth_a, toy
from plancert import BettingTest, Universe, betting_reject, signed_excess


def test_toy_example_appendix_a():
    U, space, plan = toy()
    pop = space.population([plan])
    assert abs(pop["recall"][0] - 2 / 3) < 1e-12 and abs(pop["precision"][0] - 2 / 3) < 1e-12
    kept, cost = space.plan_eval([plan], np.arange(12))
    zR, zP = signed_excess(kept, space.y_star, 0.75, 0.75)
    assert abs(zR.sum() + 0.5) < 1e-12 and abs(zP.sum() + 0.5) < 1e-12
    d = space.decomposition(plan)
    assert list(d["L"]) == [1, 1] and d["lost"] == 2           # units 5 and 3
    assert list(d["F"]) == [1, 2] and d["false_pos"] == 2      # unit 9 twice, unit 4 once
    assert cost.sum() == 6 and U.oracle_plan_cost() == 19


def test_signed_excess_identity():
    U = synth_a(5000, seed=3)
    space = space_for(U)
    rng = np.random.default_rng(0)
    plans = [space.plan_from_flat(int(f)) for f in rng.integers(0, space.grid_size, 25)]
    pop = space.population(plans)
    kept, _ = space.plan_eval(plans, np.arange(U.N))
    zR, zP = signed_excess(kept, space.y_star, 0.9, 0.8)
    Y = space.y_star.sum()
    assert np.allclose(zR.mean(0), Y / U.N * (pop["recall"] - 0.9))
    assert np.allclose(zP.mean(0), kept.sum(0) / U.N * (pop["precision"] - 0.8))
    assert np.array_equal(zR.mean(0) >= -1e-12, pop["recall"] >= 0.9 - 1e-12)


def test_grid_stats_match_direct_evaluation():
    U = synth_a(3000, seed=4)
    space = space_for(U)
    idx = np.random.default_rng(1).integers(0, U.N, 700)
    st = space.grid_stats(idx, max_elems=300_000)            # force chunking
    plans = space.all_plans()
    kept, cost = space.plan_eval(plans, idx)
    y = space.y_star[idx]
    assert np.allclose(st["tp"].ravel(), kept[y].sum(0))
    assert np.allclose(st["kept"].ravel(), kept.sum(0))
    assert np.allclose(st["cost"].ravel(), cost.sum(0), atol=1e-3)
    pg = space.population_grid()
    pp = space.population(plans)
    assert np.allclose(pg["recall"].ravel(), pp["recall"]) and np.allclose(pg["cost"].ravel(), pp["cost"], atol=1e-2)


def test_oracle_plan_cost_and_decomposition_multistage():
    U = synth_a(4000, seed=5, stages=2)
    space = space_for(U)
    assert abs(space.population([space.oracle_plan])["cost"][0] - U.oracle_plan_cost()) < 1e-6
    rng = np.random.default_rng(2)
    for f in rng.integers(0, space.grid_size, 20):
        p = space.plan_from_flat(int(f))
        d = space.decomposition(p)
        assert d["L"].sum() == d["lost"]                       # exact (Proposition 5.1)
        assert d["false_pos"] <= d["F"].sum()
        pop = space.population([p])
        assert abs(pop["recall"][0] - (1 - d["L"].sum() / space.y_star.sum())) < 1e-12


def test_weighted_mean_keeps_sign():
    """E_q[w z] = q_min N mu (Section 4.1), checked by exact enumeration."""
    rng = np.random.default_rng(3)
    N = 50
    z = rng.uniform(-0.9, 0.1, N)
    q = rng.uniform(0.2, 1.0, N); q /= q.sum()
    w = q.min() / q
    assert abs((q * w * z).sum() - q.min() * N * z.mean()) < 1e-12
    assert w.max() <= 1 + 1e-12


def test_streaming_matches_batch():
    rng = np.random.default_rng(4)
    Z = np.where(rng.random((300, 5)) < 0.93, 0.1, -0.9)
    batch = betting_reject(Z, -0.9, 0.05)
    bt = BettingTest(5, -0.9, 0.05)
    for z in Z:
        bt.update(z)
    assert np.array_equal(batch, bt.rejected)


def test_save_load_roundtrip():
    U = synth_a(500, seed=6, stages=2)
    with tempfile.TemporaryDirectory() as d:
        U.save(os.path.join(d, "u"))
        V = Universe.load(os.path.join(d, "u"))
    assert V.N == U.N and V.m == U.m
    for p, r in zip(U.predicates, V.predicates):
        assert np.array_equal(p.oracle, r.oracle) and np.allclose(p.scores, r.scores)
        assert np.array_equal(p.oracle2, r.oracle2) and p.stage_costs == r.stage_costs

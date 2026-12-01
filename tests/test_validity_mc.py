"""Monte Carlo checks of the guarantees (Theorems 4.2 and 4.4, and the fixed-sequence variant of Section 4.4). Each asserts the observed failure rate
is at most the nominal level plus three standard errors, so a correct implementation fails with tiny probability."""
import numpy as np

from helpers import space_for, synth_a
from plancert import Targets, baselines, betting_reject, plancert


def _bound(alpha, reps):
    return alpha + 3 * np.sqrt(alpha * (1 - alpha) / reps)


def test_betting_null_at_boundary():
    """Theorem 4.2 at the least favourable null: z in {-tau, 1-tau} with mean exactly 0."""
    rng = np.random.default_rng(10)
    tau, alpha, n, reps = 0.9, 0.1, 400, 4000
    Z = np.where(rng.random((n, reps)) < tau, 1 - tau, -tau)
    rate = betting_reject(Z, -tau, alpha).mean()
    assert rate <= _bound(alpha, reps), rate


def test_betting_null_rare_positives():
    """Zero-inflated recall statistic z = y (k - tau) at mean 0, positive rate 2% (the join regime)."""
    rng = np.random.default_rng(11)
    tau, alpha, n, reps, pi = 0.9, 0.1, 3000, 2000, 0.02
    y = rng.random((n, reps)) < pi
    k = rng.random((n, reps)) < tau
    Z = y * (k - tau)
    rate = betting_reject(Z, -tau, alpha).mean()
    assert rate <= _bound(alpha, reps), rate


def test_betting_has_power():
    rng = np.random.default_rng(12)
    tau, alpha, n, reps = 0.9, 0.1, 1500, 500
    Z = np.where(rng.random((n, reps)) < tau + 0.05, 1 - tau, -tau)
    assert betting_reject(Z, -tau, alpha).mean() > 0.8


def _violation_rate(method, reps=150, n=600, seed=13):
    U = synth_a(20_000, seed=7)
    space = space_for(U)
    t = Targets(0.9, 0.9, 0.1)
    rng = np.random.default_rng(seed)
    pop = {}
    viol = 0
    for _ in range(reps):
        idx = rng.integers(0, U.N, n)
        p = method(space, idx, t).plan
        if p not in pop:
            r = space.population([p]); pop[p] = (r["recall"][0], r["precision"][0])
        viol += pop[p][0] < t.recall or pop[p][1] < t.precision
    return viol / reps, reps


def test_plancert_frontier_selection_valid():
    """Theorem 4.4, with eps=0 so many candidates sit at the boundary (the hard case for validity)."""
    rate, reps = _violation_rate(lambda s, i, t: plancert(s, i, t, eps=0.0, K=16))
    assert rate <= _bound(0.1, reps), rate


def test_plancert_fixed_sequence_valid():
    rate, reps = _violation_rate(lambda s, i, t: plancert(s, i, t, eps=0.0, proposal="path",
                                                          multiplicity="fixed_sequence"))
    assert rate <= _bound(0.1, reps), rate


def test_grid_ltt_valid():
    rate, reps = _violation_rate(lambda s, i, t: baselines.b7_grid_ltt(s, i, t), reps=60)
    assert rate <= _bound(0.1, reps), rate

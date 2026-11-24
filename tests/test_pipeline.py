"""Every method runs end to end through the replay harness, including multi-stage cascades, recall-only targets,
importance-sampled calibration and the second-oracle-run (H8) scoring."""
import numpy as np

from helpers import space_for, synth_a
from plancert import Targets, baselines, plancert
from plancert.replay import hindsight, paired_bootstrap, run_replay, second_run_space, wilson


def _methods():
    M = dict(baselines.REGISTRY)
    M["PlanCert frontier"] = lambda s, i, t, q: plancert(s, i, t, q, K=8)
    M["PlanCert path union"] = lambda s, i, t, q: plancert(s, i, t, q, proposal="path")
    M["PlanCert fixed-seq"] = lambda s, i, t, q: plancert(s, i, t, q, proposal="path", multiplicity="fixed_sequence")
    return M


def test_replay_all_methods_two_filters():
    U = synth_a(10_000, seed=8)
    space = space_for(U)
    raw, summ = run_replay(space, _methods(), [800], 3, Targets(0.9, 0.9, 0.1), seed=1, log=False)
    assert {r["method"] for r in summ} == set(_methods())
    for r in raw:
        assert 0 < r["cost_ratio"] < 1.5
    b1 = [r for r in raw if r["method"] == "B1 oracle"]
    assert all(abs(r["cost_ratio"] - 1) < 1e-9 for r in b1)
    h = hindsight(space, Targets(0.9, 0.9, 0.1))
    assert h is not None and 0 < h < 1


def test_multistage_recall_only_and_h8():
    U = synth_a(6000, seed=9, stages=2)
    space = space_for(U)
    t = Targets(0.9, None, 0.1)
    M = {k: v for k, v in _methods().items() if k not in ("B7 grid LTT", "B6 posterior")}
    raw, summ = run_replay(space, M, [1000], 2, t, seed=2, extra_truth={"run2": second_run_space(space)}, log=False)
    assert all("viol_run2" in r for r in raw)


def test_importance_sampled_calibration():
    U = synth_a(8000, seed=10)
    space = space_for(U)
    s = U.predicates[0].scores[:, 0]
    q = 0.3 / U.N + 0.7 * s ** 2 / (s ** 2).sum(); q /= q.sum()
    res = plancert(space, np.random.default_rng(0).choice(U.N, 1500, p=q), Targets(0.9, 0.9, 0.1), q=q)
    assert len(res.plan) == 2


def test_wilson_and_bootstrap():
    lo, hi = wilson(10, 100)
    assert 0.05 < lo < 0.1 < hi < 0.18
    m, lo, hi = paired_bootstrap(np.ones(50), np.zeros(50))
    assert m == 1 and lo == 1 and hi == 1

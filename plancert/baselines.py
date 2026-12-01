"""Baselines B1-B7 (Section 7.2). All are our constructions in the spirit of the cited methods, not their code,
unless a released implementation is plugged in later. Each takes (space, idx, targets, q) and returns a
PlanCertResult so that the replay harness treats every method the same way.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import norm

from .plans import PASS_HI, PASS_LO, PlanSpace
from .select import PlanCertResult, Targets, _plugin, certify, plancert
from .stats import betting_reject, sampling_weights


def _scale(space, q):
    return space.U.N if q is None else 1.0


def _cheapest(space, plans, idx, q):
    if not plans:
        return None, None
    _, w_ht = sampling_weights(q, idx)
    _, _, est = _plugin(space, plans, idx, w_ht, _scale(space, q))
    b = int(np.argmin(est))
    return plans[b], float(est[b])


def _grid_plugin(space: PlanSpace, idx, q):
    _, w_ht = sampling_weights(q, idx)
    st = space.grid_stats(idx, w_ht)
    pos = max(st["pos"], 1e-12)
    rec = st["tp"] / pos
    prec = np.where(st["kept"] > 0, st["tp"] / np.maximum(st["kept"], 1e-12), 1.0)
    cost = st["cost"] / len(idx) * _scale(space, q)
    return st, rec, prec, cost


# ---------------------------------------------------------------------- B1, B2
def b1_oracle(space: PlanSpace, idx=None, t: Targets = None, q=None) -> PlanCertResult:
    return PlanCertResult(space.oracle_plan, False, info=dict(note="always oracle"))


def fixed_plan(space: PlanSpace, a: float = 0.2, b: float = 0.8):
    """(a, b) on the first proxy stage of every predicate, later stages skipped. Uses the nearest grid levels."""
    plan = []
    for j, gs in enumerate(space.grids):
        g0 = gs[0]
        la = min(g0.lo, key=lambda v: abs(v - a)); hb = min(g0.hi, key=lambda v: abs(v - b))
        want = ((la, hb),) + tuple((PASS_LO, PASS_HI) for _ in gs[1:])
        plan.append(space.cfgs[j].index(want))
    return tuple(plan)


def b2_fixed(space: PlanSpace, idx=None, t: Targets = None, q=None, a: float = 0.2, b: float = 0.8) -> PlanCertResult:
    return PlanCertResult(fixed_plan(space, a, b), False, info=dict(note="fixed thresholds, no certificate"))


# ---------------------------------------------------------------------- per-operator even split (B3, B4)
def _even_split(space: PlanSpace, idx, t: Targets, q, rule: str) -> PlanCertResult:
    """Each predicate alone (others at the oracle) gets recall-loss budget (1 - tau_R)/m and false-accept budget
    rho tau_R / m with rho = (1 - tau_P)/tau_P; by Proposition 5.1 the plan then meets both targets.
    rule='betting': betting tests with Bonferroni over 2 m |configs| (B4-style).
    rule='normal':  one-sided normal-approximation bounds at delta/(2m), no correction over configs (B3, SUPG-style)."""
    m = space.U.m
    w_test, _ = sampling_weights(q, idx)
    y = space.y_star[idx].astype(float)
    keep_r = 1 - (1 - t.recall) / m
    rho = (1 - t.precision) / t.precision if t.precision is not None else None
    plan = []
    for j in range(m):
        C = space.shape[j]
        ev = space.eval_predicate(j, range(C), idx)
        ZR = (w_test * y)[:, None] * (ev.passed.T - keep_r)
        wa = (ev.proxy_acc & ~space.U.predicates[j].oracle[idx][None, :]).T.astype(float)
        ZF = w_test[:, None] * ((rho * t.recall / m) * y[:, None] - wa) if rho is not None else None
        if rule == "betting":
            a = t.delta / ((2 if rho is not None else 1) * m * C)
            ok = betting_reject(ZR, -keep_r, a)
            if ZF is not None:
                ok &= betting_reject(ZF, -1.0, a)
        elif rule == "normal":
            z = norm.ppf(1 - t.delta / ((2 if rho is not None else 1) * m))
            def lb(Z):
                return Z.mean(0) - z * Z.std(0, ddof=1) / np.sqrt(len(Z))
            ok = lb(ZR) > 0
            if ZF is not None:
                ok &= lb(ZF) > 0
        else:
            raise ValueError(rule)
        est = (w_test[:, None] * ev.cost.T).mean(0)
        est = np.where(ok, est, np.inf)
        plan.append(int(np.argmin(est)) if np.isfinite(est).any() else space.oracle_cfg[j])
    plan = tuple(plan)
    return PlanCertResult(plan, plan != space.oracle_plan, info=dict(rule=rule))


def b3_supg_style(space, idx, t: Targets, q=None) -> PlanCertResult:
    return _even_split(space, idx, t, q, "normal")


def b4_even_split(space, idx, t: Targets, q=None) -> PlanCertResult:
    return _even_split(space, idx, t, q, "betting")


# ---------------------------------------------------------------------- B5 plug-in (no guarantee)
def b5_plugin(space: PlanSpace, idx, t: Targets, q=None) -> PlanCertResult:
    """FrugalGPT-style stand-in: the cheapest plan whose plug-in recall and precision on the calibration sample meet
    the targets, with no margin and no test."""
    if space.grid_size <= 200_000:
        _, rec, prec, cost = _grid_plugin(space, idx, q)
        ok = rec >= t.recall
        if t.precision is not None:
            ok &= prec >= t.precision
        if not ok.any():
            return PlanCertResult(space.oracle_plan, False)
        c = np.where(ok, cost, np.inf)
        return PlanCertResult(space.plan_from_flat(int(np.argmin(c))), False, est_cost=float(c.min()))
    res = plancert(space, idx, t, q, f=1.0, eps=0.0, proposal="path", multiplicity="union")
    path = res.candidates
    return PlanCertResult(path[-1] if path else space.oracle_plan, False)


# ---------------------------------------------------------------------- B6 posterior on the same sample
def b6_posterior(space: PlanSpace, idx, t: Targets, q=None) -> PlanCertResult:
    """Stretto-style: Beta(1,1) posterior lower bounds at credibility 1 - delta for recall and precision of every
    plan, computed on the same sample that selects the cheapest plan clearing both (no selection correction)."""
    if q is not None:
        raise NotImplementedError("posterior baseline is defined for uniform samples")
    st, _, _, cost = _grid_plugin(space, idx, None)
    tp = st["tp"]; fn = st["pos"] - tp; fp = st["kept"] - tp
    ok = beta_dist.ppf(t.delta, 1 + tp, 1 + fn) >= t.recall
    if t.precision is not None:
        ok &= beta_dist.ppf(t.delta, 1 + tp, 1 + fp) >= t.precision
    if not ok.any():
        return PlanCertResult(space.oracle_plan, False)
    c = np.where(ok, cost, np.inf)
    return PlanCertResult(space.plan_from_flat(int(np.argmin(c))), True, est_cost=float(c.min()))


# ---------------------------------------------------------------------- B7 grid Learn-then-Test
def b7_grid_ltt(space: PlanSpace, idx, t: Targets, q=None, test: str = "betting") -> PlanCertResult:
    """Bonferroni over the whole plan grid, every unit used for testing."""
    plans = space.all_plans()
    w_test, _ = sampling_weights(q, idx)
    ok = certify(space, plans, idx, w_test, t, t.delta / len(plans), "iut", test)
    good = [p for p, o in zip(plans, ok) if o]
    if not good:
        return PlanCertResult(space.oracle_plan, False)
    p, c = _cheapest(space, good, idx, q)
    return PlanCertResult(p, True, est_cost=c)


REGISTRY = {
    "B1 oracle": b1_oracle,
    "B2 fixed": b2_fixed,
    "B3 SUPG-style": b3_supg_style,
    "B4 even split": b4_even_split,
    "B5 plug-in": b5_plugin,
    "B6 posterior": b6_posterior,
    "B7 grid LTT": b7_grid_ltt,
}

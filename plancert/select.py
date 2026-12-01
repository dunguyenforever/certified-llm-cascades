"""PlanCert (Algorithm 1): propose candidate plans on split A, certify them on split B.

Validity (Theorem 4.4) needs only that the candidate list depends on A alone and that B is an independent
i.i.d. sample. Everything else here (plug-in estimates, frontier, coordinate moves, the final choice among
certified candidates) affects cost, not validity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .plans import Plan, PlanSpace
from .stats import reject, sampling_weights, signed_excess


@dataclass
class Targets:
    recall: float = 0.9
    precision: Optional[float] = 0.9      # None: recall-only certificate
    delta: float = 0.1


@dataclass
class PlanCertResult:
    plan: Plan
    certified: bool                       # False: fell back to the oracle plan
    candidates: List[Plan] = field(default_factory=list)
    candidate_ok: Optional[np.ndarray] = None
    est_cost: Optional[float] = None
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------- plug-in estimates
def _plugin(space: PlanSpace, plans: Sequence[Plan], idx, w_ht, N_scale):
    kept, cost = space.plan_eval(plans, idx)
    y = space.y_star[idx]
    w = w_ht[:, None]
    tp = (w * kept * y[:, None]).sum(0)
    pos = max(float((w_ht * y).sum()), 1e-12)
    kp = (w * kept).sum(0)
    rec = tp / pos
    prec = np.where(kp > 0, tp / np.maximum(kp, 1e-12), 1.0)
    est_cost = (w * cost).sum(0) / len(idx) * N_scale
    return rec, prec, est_cost


def _slack(rec, prec, t: Targets):
    sr = (rec - t.recall) / (1 - t.recall)
    if t.precision is None:
        return sr
    return np.minimum(sr, (prec - t.precision) / (1 - t.precision))


def _feasible(rec, prec, t: Targets, eps):
    ok = rec >= t.recall + eps
    if t.precision is not None:
        ok &= prec >= t.precision + eps
    return ok


def _thin(front: list, K: int) -> list:
    if len(front) <= K:
        return front
    sel = np.unique(np.round(np.linspace(0, len(front) - 1, K)).astype(int))
    return [front[i] for i in sel]


# ---------------------------------------------------------------------- proposals (use split A only)
def propose_frontier(space: PlanSpace, idxA, w_ht, N_scale, t: Targets, K: int, eps: float) -> List[Plan]:
    """Algorithm 1 lines 2-4: plug-in estimates for every plan in the grid, keep plans that clear the targets by
    eps, scan in estimated-cost order and keep a plan if its slack beats every cheaper kept plan, thin to K.
    Returned in decreasing estimated cost (conservative first), so the list also suits fixed-sequence testing."""
    st = space.grid_stats(idxA, w_ht)
    pos = max(st["pos"], 1e-12)
    rec = st["tp"] / pos
    prec = np.where(st["kept"] > 0, st["tp"] / np.maximum(st["kept"], 1e-12), 1.0)
    cost = st["cost"] / len(idxA) * N_scale
    ok = _feasible(rec, prec, t, eps)
    if not ok.any():
        return []
    sl = _slack(rec, prec, t)
    flat = np.flatnonzero(ok.ravel())
    flat = flat[np.argsort(cost.ravel()[flat], kind="stable")]
    front, best = [], -np.inf
    for f in flat:
        if sl.ravel()[f] > best:
            front.append(space.plan_from_flat(int(f))); best = sl.ravel()[f]
    front = _thin(front, K)
    return front[::-1]


def propose_path(space: PlanSpace, idxA, w_ht, N_scale, t: Targets, eps: float, max_steps: int = 10_000) -> List[Plan]:
    """Coordinate moves (Section 5.3): start at the oracle plan, repeatedly take the single-threshold move with the
    best estimated cost saving per unit of slack spent, while plug-in targets still clear eps. Never enumerates
    the grid, so it works for multi-stage cascades with huge grids. Returned conservative first."""
    cur = space.oracle_plan
    path: List[Plan] = []
    r0, p0, c0 = _plugin(space, [cur], idxA, w_ht, N_scale)
    cur_cost = c0[0]
    cur_sl = (r0[0] - t.recall) / (1 - t.recall) + ((p0[0] - t.precision) / (1 - t.precision) if t.precision else 0)
    for _ in range(max_steps):
        moves = []
        for j in range(space.U.m):
            for nb in space.neighbours(j, cur[j]):
                moves.append(cur[:j] + (nb,) + cur[j + 1:])
        if not moves:
            break
        rec, prec, cost = _plugin(space, moves, idxA, w_ht, N_scale)
        ok = _feasible(rec, prec, t, eps) & (cost < cur_cost)
        if not ok.any():
            break
        sl = (rec - t.recall) / (1 - t.recall) + ((prec - t.precision) / (1 - t.precision) if t.precision else 0)
        score = np.where(ok, (cur_cost - cost) / np.maximum(cur_sl - sl, 1e-3), -np.inf)
        b = int(np.argmax(score))
        cur, cur_cost, cur_sl = moves[b], cost[b], sl[b]
        path.append(cur)
    return path


# ---------------------------------------------------------------------- certification (use split B only)
def certify(space: PlanSpace, plans: Sequence[Plan], idxB, w_test, t: Targets, alpha, joint: str = "iut",
            test: str = "betting") -> np.ndarray:
    """Intersection-union certification (Proposition 4.3) of each plan at level alpha (scalar or per plan).
    joint='split' uses alpha/2 per target instead (the union-bound baseline)."""
    if not len(plans):
        return np.zeros(0, bool)
    kept, _ = space.plan_eval(plans, idxB)
    zR, zP = signed_excess(kept, space.y_star[idxB], t.recall, t.precision if t.precision is not None else 0.0)
    a = np.broadcast_to(np.asarray(alpha, float), (len(plans),))
    if joint == "split" and t.precision is not None:
        a = a / 2
    w = np.asarray(w_test, float)[:, None]
    okR = reject(w * zR, -t.recall, 1 - t.recall, a, test)
    if t.precision is None:
        return okR
    okP = reject(w * zP, -t.precision, 1 - t.precision, a, test)
    return okR & okP


# ---------------------------------------------------------------------- the procedure
def plancert(space: PlanSpace, idx: np.ndarray, t: Targets, q: Optional[np.ndarray] = None, f: float = 0.3,
             K: int = 8, eps: float = 0.02, proposal: str = "auto", multiplicity: str = "union",
             joint: str = "iut", test: str = "betting", grid_limit: int = 200_000) -> PlanCertResult:
    """Run PlanCert on the labeled sample idx (unit indices in draw order, drawn i.i.d. from q, uniform if None).

    proposal: 'frontier' (enumerate the grid on A), 'path' (coordinate moves), or 'auto' (frontier if the grid has at
              most grid_limit plans).
    multiplicity: 'union' tests K candidates at delta/K and returns the cheapest certified (Theorem 4.4);
                  'fixed_sequence' tests in order at delta each and returns the last certified prefix plan (fixed-sequence variant, Section 4.4).
    joint: 'iut' (no split of delta, Proposition 4.3) or 'split' (delta/2 per target).
    """
    idx = np.asarray(idx)
    n = len(idx)
    nA = int(n * f)
    A, B = idx[:nA], idx[nA:]
    w_test_all, w_ht_all = sampling_weights(q, idx)
    N_scale = space.U.N if q is None else 1.0          # (1/n) sum c / q estimates the total cost
    w_htA = w_ht_all[:nA]; w_testB = w_test_all[nA:]
    if proposal == "auto":
        proposal = "frontier" if space.grid_size <= grid_limit else "path"
    if proposal == "frontier":
        cands = propose_frontier(space, A, w_htA, N_scale, t, K, eps)
    elif proposal == "path":
        cands = propose_path(space, A, w_htA, N_scale, t, eps)
        if multiplicity == "union" and K > 0:          # K <= 0: Bonferroni over the whole path
            cands = _thin(cands, K)
    else:
        raise ValueError(proposal)
    fallback = PlanCertResult(space.oracle_plan, False, cands, np.zeros(len(cands), bool), info=dict(proposal=proposal))
    if not cands:
        return fallback
    if multiplicity == "union":
        ok = certify(space, cands, B, w_testB, t, t.delta / len(cands), joint, test)
        if not ok.any():
            fallback.candidate_ok = ok
            return fallback
        good = [c for c, o in zip(cands, ok) if o]
        # choose the cheapest certified candidate by estimated cost on the whole sample (any rule is valid here)
        _, _, est = _plugin(space, good, idx, w_ht_all, N_scale)
        b = int(np.argmin(est))
        return PlanCertResult(good[b], True, cands, ok, float(est[b]), dict(proposal=proposal))
    if multiplicity == "fixed_sequence":
        ok = certify(space, cands, B, w_testB, t, t.delta, joint, test)
        last = None
        for c, o in zip(cands, ok):
            if not o:
                break
            last = c
        if last is None:
            fallback.candidate_ok = ok
            return fallback
        return PlanCertResult(last, True, cands, ok, info=dict(proposal=proposal))
    raise ValueError(multiplicity)


def plancert_twofold(space: PlanSpace, idx: np.ndarray, t: Targets, q: Optional[np.ndarray] = None, **kw
                     ) -> PlanCertResult:
    """Cross-fitted variant: run PlanCert on (A, B) and on (B, A) with halves of the sample, each at delta/2, and
    return the cheaper result by estimated cost. A union bound over the two folds keeps the level at delta."""
    idx = np.asarray(idx)
    h = len(idx) // 2
    t2 = Targets(t.recall, t.precision, t.delta / 2)
    r1 = plancert(space, idx, t2, q, f=0.5, **kw)
    r2 = plancert(space, np.concatenate([idx[h:], idx[:h]]), t2, q, f=0.5, **kw)
    res = [r for r in (r1, r2) if r.certified]
    if not res:
        return r1
    _, w_ht = sampling_weights(q, idx)
    _, _, est = _plugin(space, [r.plan for r in res], idx, w_ht, space.U.N if q is None else 1.0)
    best = res[int(np.argmin(est))]
    best.info["twofold"] = True
    return best

"""Cascade configurations and plan evaluation (Sections 3 and 4.7).

A predicate j with S_j proxy stages has one StageGrid per stage. A stage configuration is a pair (a, b) with
a <= b: a unit reaching the stage is rejected if s < a, accepted if s >= b, otherwise passed on. A stage with
a <= 0 and b > 1 is skipped (no call, no cost). Units passed by the last proxy stage go to the oracle.

A predicate configuration is one stage configuration per stage; a plan is one predicate configuration per
predicate, identified by a tuple of configuration indices. Predicates run in the universe's order with
short-circuiting, so predicate j is visited only by units every earlier predicate accepted.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .universe import Universe

Plan = Tuple[int, ...]
PASS_LO = 0.0
PASS_HI = 1.01


@dataclass
class StageGrid:
    """Threshold levels for one proxy stage. The pass-through levels (0, 1.01) are always added."""
    lo: Sequence[float]
    hi: Sequence[float]

    def __post_init__(self):
        self.lo = sorted(set([PASS_LO] + [float(v) for v in self.lo]))
        self.hi = sorted(set([PASS_HI] + [float(v) for v in self.hi]))

    def pairs(self) -> List[Tuple[int, int]]:
        return [(i, k) for i, a in enumerate(self.lo) for k, b in enumerate(self.hi) if a <= b]

    @classmethod
    def uniform(cls, lo_max: float = 0.7, hi_min: float = 0.5, step: float = 0.05) -> "StageGrid":
        lo = np.round(np.arange(0.0, lo_max + 1e-9, step), 4)
        hi = np.round(np.arange(hi_min, 1.0 + 1e-9, step), 4)
        return cls(list(lo), list(hi))


@dataclass
class PredEval:
    """Outcome of one predicate under several configurations on a set of units (rows: configs, cols: units)."""
    passed: np.ndarray       # accepted by a proxy stage or by the oracle
    cost: np.ndarray         # cost of the stages and oracle actually visited (given the unit reaches j)
    proxy_acc: np.ndarray    # accepted by a proxy stage
    proxy_rej: np.ndarray    # rejected by a proxy stage


class PlanSpace:
    def __init__(self, universe: Universe, grids: Sequence[Sequence[StageGrid]]):
        if len(grids) != universe.m:
            raise ValueError("one list of StageGrids per predicate")
        self.U = universe
        self.grids = [list(g) for g in grids]
        self.level_cfgs: List[List[Tuple[Tuple[int, int], ...]]] = []   # per predicate: per config, level indices per stage
        self.cfgs: List[List[Tuple[Tuple[float, float], ...]]] = []      # per predicate: per config, (a, b) per stage
        self.oracle_cfg: List[int] = []
        for j, (p, gs) in enumerate(zip(universe.predicates, self.grids)):
            if len(gs) != p.n_stages:
                raise ValueError(f"predicate {p.name}: {p.n_stages} stages but {len(gs)} grids")
            lv = list(itertools.product(*[g.pairs() for g in gs]))
            self.level_cfgs.append(lv)
            self.cfgs.append([tuple((g.lo[i], g.hi[k]) for g, (i, k) in zip(gs, c)) for c in lv])
            self.oracle_cfg.append(self.cfgs[j].index(tuple((PASS_LO, PASS_HI) for _ in gs)))
        self._lv_index = [{c: i for i, c in enumerate(lv)} for lv in self.level_cfgs]
        self.y_star = universe.y_star()

    # ------------------------------------------------------------------ basic objects
    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(len(c) for c in self.cfgs)

    @property
    def grid_size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def oracle_plan(self) -> Plan:
        return tuple(self.oracle_cfg)

    def all_plans(self) -> List[Plan]:
        return [tuple(int(v) for v in p) for p in itertools.product(*[range(c) for c in self.shape])]

    def plan_from_flat(self, flat: int) -> Plan:
        return tuple(int(v) for v in np.unravel_index(flat, self.shape))

    def describe(self, plan: Plan) -> str:
        return " | ".join(f"{p.name}: " + ", ".join(f"({a:g},{b:g})" for a, b in self.cfgs[j][c])
                          for j, (p, c) in enumerate(zip(self.U.predicates, plan)))

    def neighbours(self, j: int, c: int) -> List[int]:
        """Configurations of predicate j one threshold move more aggressive than c (raise one a, lower one b)."""
        out = []
        cur = self.level_cfgs[j][c]
        for k, (g, (i, h)) in enumerate(zip(self.grids[j], cur)):
            for ni, nh in ((i + 1, h), (i, h - 1)):
                if 0 <= ni < len(g.lo) and 0 <= nh < len(g.hi) and g.lo[ni] <= g.hi[nh]:
                    new = cur[:k] + ((ni, nh),) + cur[k + 1:]
                    out.append(self._lv_index[j][new])
        return out

    # ------------------------------------------------------------------ evaluation
    def eval_predicate(self, j: int, configs: Sequence[int], idx: np.ndarray) -> PredEval:
        p = self.U.predicates[j]
        sc = p.scores[idx]
        orc = p.oracle[idx]
        n, C = len(idx), len(configs)
        passed = np.zeros((C, n), bool); cost = np.zeros((C, n), np.float64)
        pacc = np.zeros((C, n), bool); prej = np.zeros((C, n), bool)
        for r, c in enumerate(configs):
            und = np.ones(n, bool)
            for k, (a, b) in enumerate(self.cfgs[j][c]):
                if a <= PASS_LO and b > 1.0:
                    continue                       # stage skipped
                cost[r] += p.stage_costs[k] * und
                acc = und & (sc[:, k] >= b); rej = und & (sc[:, k] < a)
                pacc[r] |= acc; prej[r] |= rej
                und &= ~(acc | rej)
            cost[r] += p.oracle_cost * und
            passed[r] = pacc[r] | (und & orc)
        return PredEval(passed, cost, pacc, prej)

    def plan_eval(self, plans: Sequence[Plan], idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """For each plan and unit: kept indicator 1[x in Yhat] and execution cost. Shapes (n, K)."""
        idx = np.asarray(idx)
        n, K = len(idx), len(plans)
        kept = np.ones((n, K), bool); cost = np.zeros((n, K))
        P = np.asarray(plans).reshape(K, -1)
        for j in range(self.U.m):
            uniq, inv = np.unique(P[:, j], return_inverse=True)
            ev = self.eval_predicate(j, list(uniq), idx)
            cost += kept * ev.cost[inv].T
            kept &= ev.passed[inv].T
        return kept, cost

    def grid_stats(self, idx: np.ndarray, w: Optional[np.ndarray] = None, max_elems: int = 40_000_000
                   ) -> Dict[str, np.ndarray]:
        """Weighted sums over units for every plan in the grid (Section 4.7), as arrays of shape self.shape:
        tp = sum w 1[x in Y*] 1[x in Yhat], kept = sum w 1[x in Yhat], cost = sum w cost(x); plus pos = sum w 1[x in Y*]."""
        idx = np.asarray(idx)
        w = np.ones(len(idx)) if w is None else np.asarray(w, float)
        G = self.grid_size
        chunk = max(1, max_elems // max(G, 1))
        tp = np.zeros(G); kept = np.zeros(G); cost = np.zeros(G)
        for s in range(0, len(idx), chunk):
            u = idx[s:s + chunk]; ww = w[s:s + chunk]
            keep = np.ones((1, len(u)), np.float32); cst = np.zeros((1, len(u)), np.float32)
            for j in range(self.U.m):
                ev = self.eval_predicate(j, range(self.shape[j]), u)
                Pn = keep.shape[0]
                cst = (cst[:, None, :] + keep[:, None, :] * ev.cost[None].astype(np.float32)).reshape(Pn * self.shape[j], -1)
                keep = (keep[:, None, :] * ev.passed[None].astype(np.float32)).reshape(Pn * self.shape[j], -1)
            y = self.y_star[u].astype(np.float64)
            tp += keep @ (y * ww); kept += keep @ ww; cost += cst @ ww
        return dict(tp=tp.reshape(self.shape), kept=kept.reshape(self.shape), cost=cost.reshape(self.shape),
                    pos=float((self.y_star[idx] * w).sum()))

    # ------------------------------------------------------------------ population quantities
    def population(self, plans: Sequence[Plan], chunk: int = 200_000) -> Dict[str, np.ndarray]:
        """Exact recall, precision and execution cost of each plan on the whole universe."""
        K = len(plans)
        tp = np.zeros(K); kept = np.zeros(K); cost = np.zeros(K)
        for s in range(0, self.U.N, chunk):
            u = np.arange(s, min(s + chunk, self.U.N))
            k, c = self.plan_eval(plans, u)
            y = self.y_star[u]
            tp += k[y].sum(0); kept += k.sum(0); cost += c.sum(0)
        pos = self.y_star.sum()
        rec = tp / pos if pos > 0 else np.ones(K)
        prec = np.where(kept > 0, tp / np.maximum(kept, 1), 1.0)
        return dict(recall=rec, precision=prec, cost=cost, kept=kept, tp=tp)

    def population_grid(self) -> Dict[str, np.ndarray]:
        st = self.grid_stats(np.arange(self.U.N))
        pos = st["pos"]
        return dict(recall=st["tp"] / pos if pos > 0 else np.ones(self.shape),
                    precision=np.where(st["kept"] > 0, st["tp"] / np.maximum(st["kept"], 1), 1.0),
                    cost=st["cost"])

    def decomposition(self, plan: Plan) -> Dict[str, np.ndarray]:
        """Proposition 5.1 on the whole universe: L_j lost positives and F_j false accepts per predicate."""
        idx = np.arange(self.U.N)
        reach = np.ones(self.U.N, bool)
        L = []; fmask = []
        for j, c in enumerate(plan):
            ev = self.eval_predicate(j, [c], idx)
            L.append(int((reach & self.y_star & ev.proxy_rej[0]).sum()))
            fmask.append(reach & ~self.U.predicates[j].oracle & ev.proxy_acc[0])
            reach &= ev.passed[0]
        yhat = reach
        F = [int((f & yhat & ~self.y_star).sum()) for f in fmask]
        return dict(L=np.array(L), F=np.array(F), lost=int((self.y_star & ~yhat).sum()),
                    false_pos=int((yhat & ~self.y_star).sum()))

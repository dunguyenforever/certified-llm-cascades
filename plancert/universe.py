"""Cached universe: one realization of the oracle outputs plus every proxy-stage score (Section 3 and the
replay protocol of Section 7.6). Everything downstream is computed from this cache with no model calls.

On disk a universe is a directory with
    meta.json      name, N, predicate names, stage costs, oracle costs, free-form notes
    arrays.npz     oracle_<j> (N,) uint8, scores_<j> (N, S_j) float32, optional oracle2_<j> (N,) uint8,
                   optional groups_<j> (N,) int64
Units are rows for a filter workload and pairs for a join workload; for a join, a predicate that reads one
side of the pair is stored per pair (broadcast), see Section 3. Such a predicate may carry `groups`: the id of
the row each unit (pair) reads. Its oracle_cost and stage_costs are then per pair, i.e. the per-row call cost
divided by the number of pairs that contain the row, so that execution cost is exact when every pair of a row
gets the same decision. Label mode 'rows' charges one oracle call per distinct row in a calibration sample.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class Predicate:
    name: str
    oracle: np.ndarray                 # (N,) bool: o_j(x)
    scores: np.ndarray                 # (N, S) float in [0, 1]: s_jk(x), one column per proxy stage
    stage_costs: Sequence[float]       # (S,) cost of one call to each proxy stage
    oracle_cost: float                 # cost of one oracle call
    oracle2: Optional[np.ndarray] = None   # optional second, independent oracle run (H8)
    groups: Optional[np.ndarray] = None    # optional (N,) int: id of the row a one-sided predicate reads

    def __post_init__(self):
        self.oracle = np.asarray(self.oracle).astype(bool)
        s = np.asarray(self.scores, dtype=np.float32)
        self.scores = s[:, None] if s.ndim == 1 else s
        self.stage_costs = [float(c) for c in self.stage_costs]
        if self.scores.shape[0] != self.oracle.shape[0]:
            raise ValueError(f"{self.name}: scores and oracle have different lengths")
        if self.scores.shape[1] != len(self.stage_costs):
            raise ValueError(f"{self.name}: {self.scores.shape[1]} score columns but {len(self.stage_costs)} stage costs")
        if np.isnan(self.scores).any():
            raise ValueError(f"{self.name}: NaN scores")
        if self.oracle2 is not None:
            self.oracle2 = np.asarray(self.oracle2).astype(bool)
        if self.groups is not None:
            self.groups = np.asarray(self.groups).astype(np.int64)
            if self.groups.shape != self.oracle.shape:
                raise ValueError(f"{self.name}: groups and oracle have different lengths")
            if self.groups.min() < 0:
                raise ValueError(f"{self.name}: negative group id")

    def row_cost(self) -> np.ndarray:
        """Oracle cost of one call on each row (group id): the per-unit oracle cost times the row's unit count."""
        if self.groups is None:
            raise ValueError(f"{self.name}: no groups")
        return self.oracle_cost * np.bincount(self.groups).astype(np.float64)

    @property
    def n_stages(self) -> int:
        return self.scores.shape[1]


@dataclass
class Universe:
    name: str
    predicates: List[Predicate]        # in execution order
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        ns = {p.oracle.shape[0] for p in self.predicates}
        if len(ns) != 1:
            raise ValueError("all predicates must cover the same units")

    @property
    def N(self) -> int:
        return self.predicates[0].oracle.shape[0]

    @property
    def m(self) -> int:
        return len(self.predicates)

    def y_star(self, second_run: bool = False) -> np.ndarray:
        """Membership in the oracle plan Y* (or in the plan of the second oracle run)."""
        y = np.ones(self.N, bool)
        for p in self.predicates:
            o = p.oracle2 if second_run else p.oracle
            if o is None:
                raise ValueError(f"{p.name}: no second oracle run stored")
            y &= o
        return y

    def oracle_plan_cost(self) -> float:
        """Execution cost of the always-oracle plan B1 with short-circuiting."""
        reach = np.ones(self.N, bool)
        cost = 0.0
        for p in self.predicates:
            cost += p.oracle_cost * reach.sum()
            reach &= p.oracle
        return float(cost)

    def label_cost(self, mode: str = "all") -> np.ndarray:
        """Oracle cost of labeling each unit for calibration.
        mode='all': every predicate's oracle is called (conservative; what the simulations charge).
        mode='short': short-circuit labeling, stop at the first predicate the oracle rejects.
        mode='rows' is not per unit; see label_cost_sample."""
        if mode == "all":
            return np.full(self.N, sum(p.oracle_cost for p in self.predicates))
        if mode == "short":
            reach = np.ones(self.N, bool)
            c = np.zeros(self.N)
            for p in self.predicates:
                c += p.oracle_cost * reach
                reach &= p.oracle
            return c
        raise ValueError(mode)

    def label_cost_sample(self, idx: np.ndarray, mode: str = "all") -> float:
        """Oracle cost of labeling the calibration sample idx (with repeats, as drawn).
        mode='all' / 'short': the per-unit costs of label_cost(mode), summed over idx.
        mode='rows': a predicate with groups is called once per distinct row in idx, at that row's call cost
        (Predicate.row_cost); a predicate without groups is called on every sampled unit, as in 'all'."""
        idx = np.asarray(idx)
        if mode != "rows":
            return float(self.label_cost(mode)[idx].sum())
        c = 0.0
        for p in self.predicates:
            if p.groups is None:
                c += p.oracle_cost * len(idx)
            else:
                c += float(p.row_cost()[np.unique(p.groups[idx])].sum())
        return float(c)

    # ------------------------------------------------------------------ IO
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        arrays = {}
        meta = dict(name=self.name, N=self.N, meta=self.meta, predicates=[])
        for j, p in enumerate(self.predicates):
            arrays[f"oracle_{j}"] = p.oracle.astype(np.uint8)
            arrays[f"scores_{j}"] = p.scores.astype(np.float32)
            if p.oracle2 is not None:
                arrays[f"oracle2_{j}"] = p.oracle2.astype(np.uint8)
            if p.groups is not None:
                arrays[f"groups_{j}"] = p.groups.astype(np.int64)
            meta["predicates"].append(dict(name=p.name, stage_costs=list(p.stage_costs), oracle_cost=p.oracle_cost))
        np.savez_compressed(os.path.join(path, "arrays.npz"), **arrays)
        with open(os.path.join(path, "meta.json"), "w", encoding="utf8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Universe":
        with open(os.path.join(path, "meta.json"), encoding="utf8") as f:
            meta = json.load(f)
        arr = np.load(os.path.join(path, "arrays.npz"))
        preds = []
        for j, pm in enumerate(meta["predicates"]):
            preds.append(Predicate(name=pm["name"], oracle=arr[f"oracle_{j}"], scores=arr[f"scores_{j}"],
                                   stage_costs=pm["stage_costs"], oracle_cost=pm["oracle_cost"],
                                   oracle2=arr[f"oracle2_{j}"] if f"oracle2_{j}" in arr.files else None,
                                   groups=arr[f"groups_{j}"] if f"groups_{j}" in arr.files else None))
        return cls(name=meta["name"], predicates=preds, meta=meta.get("meta", {}))

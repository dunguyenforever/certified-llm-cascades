"""Replay protocol (Sections 7.5 and 7.6).

The universe cache gives exact population recall, precision and cost for any plan, so a repetition only draws a
fresh calibration sample and runs each method on it: no model calls. Methods share the sampled units within a
repetition (common random numbers), so cost differences are paired.
"""
from __future__ import annotations

import csv
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .plans import Plan, PlanSpace
from .select import PlanCertResult, Targets
from .universe import Predicate, Universe

Method = Callable[..., PlanCertResult]
NO_LABELS = {"B1 oracle", "B2 fixed"}         # methods that spend no calibration labels


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, B: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile bootstrap interval for mean(a - b) over paired repetitions."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi)


def second_run_space(space: PlanSpace) -> PlanSpace:
    """The same plan space over the second, independent oracle run (hypothesis H8): both the oracle-stage decisions
    and Y* come from the second run."""
    preds = []
    for p in space.U.predicates:
        if p.oracle2 is None:
            raise ValueError(f"{p.name}: no second oracle run")
        preds.append(Predicate(p.name, p.oracle2, p.scores, p.stage_costs, p.oracle_cost))
    U2 = Universe(space.U.name + " (oracle run 2)", preds, space.U.meta)
    return PlanSpace(U2, space.grids)


class PlanTruth:
    """Caches the exact population metrics of plans."""

    def __init__(self, space: PlanSpace):
        self.space = space
        self.cache: Dict[Plan, tuple] = {}

    def __call__(self, plan: Plan):
        if plan not in self.cache:
            pop = self.space.population([plan])
            self.cache[plan] = (float(pop["recall"][0]), float(pop["precision"][0]), float(pop["cost"][0]))
        return self.cache[plan]


def run_replay(space: PlanSpace, methods: Dict[str, Method], ns: Sequence[int], R: int, t: Targets,
               seed: int, q: Optional[np.ndarray] = None, label_mode: str = "all",
               extra_truth: Optional[Dict[str, PlanSpace]] = None, out_raw: Optional[str] = None,
               out_summary: Optional[str] = None, workload: str = "", log: bool = True,
               shard: Optional[Tuple[int, int]] = None, log_plans: bool = False):
    """Run every method R times at every calibration size n.

    extra_truth: optional {name: PlanSpace} scored in addition to the primary truth (e.g. {'run2': second_run_space(space)}
                 for H8); violations against each are reported in columns viol_<name>.
    shard: optional (k, K). Every shard draws the same calibration samples in the same order (the random stream is
           consumed identically), but only evaluates the repetitions whose running index g satisfies g % K == k, so
           the union of the K shards' raw rows equals one unsharded run.
    log_plans: also write the delivered plan (config index per predicate, '-'-joined) in a last raw column `plan`.
    Returns (raw_rows, summary_rows); also writes CSVs if paths are given."""
    rng = np.random.default_rng(seed)
    truth = PlanTruth(space)
    extra = {k: PlanTruth(v) for k, v in (extra_truth or {}).items()}
    oracle_cost = space.U.oracle_plan_cost()
    lab = None if label_mode == "rows" else space.U.label_cost(label_mode)
    raw: List[dict] = []
    t0 = time.time()
    g = -1
    for n in ns:
        for r in range(R):
            if q is None:
                idx = rng.integers(0, space.U.N, n)
            else:
                idx = rng.choice(space.U.N, size=n, replace=True, p=q)
            g += 1
            if shard is not None and g % shard[1] != shard[0]:
                continue
            label_cost = (space.U.label_cost_sample(idx, "rows") if lab is None else float(lab[idx].sum()))
            for name, fn in methods.items():
                tm = time.time()
                res = fn(space, idx, t, q)
                rec, prec, ex = truth(res.plan)
                viol = rec < t.recall or (t.precision is not None and prec < t.precision)
                spent = 0.0 if name in NO_LABELS else label_cost
                row = dict(workload=workload, n_cal=n, rep=r, method=name, recall=rec, precision=prec,
                           violated=int(viol), exec_cost=ex, label_cost=spent,
                           cost_ratio=(ex + spent) / oracle_cost,
                           fallback=int(res.plan == space.oracle_plan), seconds=round(time.time() - tm, 3))
                for k, tr in extra.items():
                    r2, p2, _ = tr(res.plan)
                    row[f"viol_{k}"] = int(r2 < t.recall or (t.precision is not None and p2 < t.precision))
                    row[f"recall_{k}"], row[f"precision_{k}"] = r2, p2     # for the size of a miss (H9)
                if log_plans:
                    row["plan"] = "-".join(str(int(c)) for c in res.plan)
                raw.append(row)
        if log:
            print(f"[{workload}] n={n} done, {time.time() - t0:.0f}s", flush=True)
    summary = summarize(raw)
    if out_raw:
        _write(out_raw, raw)
    if out_summary:
        _write(out_summary, summary)
    return raw, summary


def summarize(raw: List[dict]) -> List[dict]:
    out = []
    # methods keep the order they ran in; a set would order them by string hash, which differs between processes
    keys = sorted(dict.fromkeys((r["workload"], r["n_cal"], r["method"]) for r in raw), key=lambda k: (k[0], k[1]))
    extra_cols = [k for k in (raw[0].keys() if raw else []) if k.startswith("viol_")]
    for wl, n, m in keys:
        rows = [r for r in raw if r["workload"] == wl and r["n_cal"] == n and r["method"] == m]
        R = len(rows)
        v = sum(r["violated"] for r in rows)
        lo, hi = wilson(v, R)
        c = np.array([r["cost_ratio"] for r in rows])
        d = dict(workload=wl, n_cal=n, method=m, runs=R, violation_rate=round(v / R, 4),
                 viol_se=round(float(np.sqrt(v / R * (1 - v / R) / R)), 4), wilson_lo=round(lo, 4), wilson_hi=round(hi, 4),
                 mean_cost_ratio=round(float(c.mean()), 4), sd_cost_ratio=round(float(c.std()), 4),
                 oracle_fallback=round(sum(r["fallback"] for r in rows) / R, 4))
        for k in extra_cols:
            d[k + "_rate"] = round(sum(r[k] for r in rows) / R, 4)
        out.append(d)
    return out


def hindsight(space: PlanSpace, t: Targets) -> Optional[float]:
    """Cheapest feasible execution cost over the grid, as a fraction of the oracle plan (enumerates the grid)."""
    pop = space.population_grid()
    ok = pop["recall"] >= t.recall
    if t.precision is not None:
        ok &= pop["precision"] >= t.precision
    if not ok.any():
        return None
    return float(pop["cost"][ok].min() / space.U.oracle_plan_cost())


def _write(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

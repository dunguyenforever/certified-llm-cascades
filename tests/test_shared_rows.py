"""Exact checks of shared rows on a pair universe (W5): Predicate.groups, label mode 'rows', the per-pair cost of a
one-sided filter, the build_universe 'broadcast' option and the per-predicate --grid of run_replay.py."""
import csv
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from plancert import PlanSpace, Predicate, StageGrid, Universe
from plancert.replay import run_replay
from plancert.select import PlanCertResult, Targets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 3 left rows x 4 right rows = 12 pairs, unit u = 4 * i + j. The filter reads the left row i only.
NL, NR = 3, 4
F_ROW = np.array([1, 0, 1], bool)                 # filter oracle per left row
F_SCORE = np.array([0.95, 0.05, 0.5])             # Haiku score per left row
C_F_ORACLE_ROW, C_F_PROXY_ROW = 0.6, 0.012        # per-row call costs
J = np.array([[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 1, 0]], bool)
J_SCORE = np.array([[.9, .1, .3, .7], [.8, .9, .2, .1], [.2, .95, .55, .05]])


def toy(groups=True):
    i = np.repeat(np.arange(NL), NR)
    f = Predicate("acting", F_ROW[i], F_SCORE[i], [C_F_PROXY_ROW / NR], C_F_ORACLE_ROW / NR,
                  groups=i if groups else None)
    j = Predicate("join", J.ravel(), J_SCORE.ravel(), [0.0], 1.0)
    return Universe("toyW5", [f, j])


def test_row_cost_and_label_modes():
    U = toy()
    assert np.allclose(U.predicates[0].row_cost(), [C_F_ORACLE_ROW] * NL)
    idx = np.array([0, 1, 1, 9, 10, 0])            # rows 0, 0, 0, 2, 2, 0: two distinct left rows
    want = 2 * C_F_ORACLE_ROW + 6 * 1.0
    assert abs(U.label_cost_sample(idx, "rows") - want) < 1e-12
    # 'all' and 'short' are unchanged and agree with the per-unit vector
    for mode in ("all", "short"):
        assert U.label_cost_sample(idx, mode) == float(U.label_cost(mode)[idx].sum())
    assert abs(U.label_cost_sample(idx, "all") - 6 * (C_F_ORACLE_ROW / NR + 1.0)) < 1e-12
    # without groups, 'rows' charges every sampled unit, as 'all' does
    V = toy(groups=False)
    assert abs(V.label_cost_sample(idx, "rows") - V.label_cost_sample(idx, "all")) < 1e-12


def test_exec_cost_equals_row_level_cost():
    """Per-pair filter costs = per-row costs / NR give the row-level execution cost exactly, for every plan."""
    U = toy()
    g = StageGrid([.1, .2, .4], [.6, .8, .9])
    space = PlanSpace(U, [[g], [StageGrid.uniform(0.6, 0.5, 0.05)]])
    plans = space.all_plans()
    _, cost = space.plan_eval(plans, np.arange(U.N))
    for k, plan in enumerate(plans):
        (a, b), = space.cfgs[0][plan[0]]
        skip = a <= 0.0 and b > 1.0
        if skip:
            und, passed = np.ones(NL, bool), F_ROW.copy()
        else:
            und = ~((F_SCORE >= b) | (F_SCORE < a))
            passed = (F_SCORE >= b) | (und & F_ROW)
        row_cost = (0.0 if skip else NL * C_F_PROXY_ROW) + C_F_ORACLE_ROW * und.sum()
        (ja, jb), = space.cfgs[1][plan[1]]
        jskip = ja <= 0.0 and jb > 1.0
        jund = np.ones_like(J) if jskip else ~((J_SCORE >= jb) | (J_SCORE < ja))
        join_cost = (jund * passed[:, None]).sum() * 1.0
        assert abs(cost[:, k].sum() - (row_cost + join_cost)) < 1e-9, (plan, cost[:, k].sum(), row_cost + join_cost)
    # B1 = filter oracle on every row + join oracle on the pairs of accepted rows
    assert abs(U.oracle_plan_cost() - (NL * C_F_ORACLE_ROW + NR * F_ROW.sum())) < 1e-9


def test_replay_rows_label_cost():
    U = toy()
    space = PlanSpace(U, [[StageGrid([.1], [.9])], [StageGrid([.1], [.9])]])
    m = {"oracle-labeled": lambda s, i, t, q: PlanCertResult(s.oracle_plan, False)}
    raw, _ = run_replay(space, m, [5, 7], 3, Targets(0.9, 0.9, 0.1), seed=3, label_mode="rows", log=False)
    rng = np.random.default_rng(3)
    k = 0
    for n in (5, 7):
        for _ in range(3):
            idx = rng.integers(0, U.N, n)
            rows = len(np.unique(idx // NR))
            assert abs(raw[k]["label_cost"] - (rows * C_F_ORACLE_ROW + n)) < 1e-12
            k += 1
    assert "plan" not in raw[0]
    raw_p, _ = run_replay(space, m, [5], 1, Targets(0.9, 0.9, 0.1), seed=3, label_mode="rows", log=False,
                          log_plans=True)
    assert raw_p[0]["plan"] == "-".join(str(c) for c in space.oracle_plan)
    # label mode 'all' on the same universe is unchanged by the groups
    raw_all, _ = run_replay(space, m, [5], 2, Targets(0.9, 0.9, 0.1), seed=3, label_mode="all", log=False)
    rng = np.random.default_rng(3)
    for r in raw_all:
        idx = rng.integers(0, U.N, 5)
        assert r["label_cost"] == float(U.label_cost("all")[idx].sum())


def test_save_load_groups_and_compat():
    with tempfile.TemporaryDirectory() as d:
        toy().save(os.path.join(d, "g"))
        V = Universe.load(os.path.join(d, "g"))
        assert np.array_equal(V.predicates[0].groups, np.repeat(np.arange(NL), NR))
        assert V.predicates[1].groups is None
        toy(groups=False).save(os.path.join(d, "n"))
        assert not any(f.startswith("groups_") for f in np.load(os.path.join(d, "n", "arrays.npz")).files)
        assert Universe.load(os.path.join(d, "n")).predicates[0].groups is None


def _w(path, header, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def test_build_universe_broadcast_and_grid_list():
    with tempfile.TemporaryDirectory() as d:
        units = [f"L{i:03d}_R{j:03d}" for i in range(NL) for j in range(NR)]
        _w(os.path.join(d, "units.csv"), ["unit_id"], [[u] for u in units])
        # rows listed out of order on purpose: groups follow the CSV order, decisions follow the row id
        order = [2, 0, 1]
        _w(os.path.join(d, "acting.csv"), ["unit_id", "oracle", "proxy_haiku"],
           [[f"L{i:03d}", int(F_ROW[i]), F_SCORE[i]] for i in order])
        _w(os.path.join(d, "join.csv"), ["unit_id", "oracle", "proxy_emb"],
           [[u, int(J.ravel()[k]), J_SCORE.ravel()[k]] for k, u in enumerate(units)])
        spec = {"name": "toyW5", "units": "units.csv", "predicates": [
            {"name": "acting", "file": "acting.csv", "oracle_column": "oracle", "score_columns": ["proxy_haiku"],
             "stage_costs": [C_F_PROXY_ROW / NR], "oracle_cost": C_F_ORACLE_ROW / NR,
             "broadcast": {"sep": "_", "part": 0}},
            {"name": "join", "file": "join.csv", "oracle_column": "oracle", "score_columns": ["proxy_emb"],
             "stage_costs": [0.0], "oracle_cost": 1.0}]}
        json.dump(spec, open(os.path.join(d, "spec.json"), "w"))
        env = dict(os.environ, PYTHONPATH=ROOT)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_universe.py"),
                        os.path.join(d, "spec.json"), os.path.join(d, "u")], check=True, env=env,
                       capture_output=True)
        V, U = Universe.load(os.path.join(d, "u")), toy()
        for p, r in zip(U.predicates, V.predicates):
            assert np.array_equal(p.oracle, r.oracle) and np.allclose(p.scores, r.scores)
        assert np.array_equal(V.predicates[0].groups, np.array([order.index(i) for i in range(NL)]).repeat(NR))
        assert np.allclose(V.predicates[0].row_cost()[V.predicates[0].groups], C_F_ORACLE_ROW)
        out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_replay.py"), os.path.join(d, "u"),
                              "--grid", "three,join", "--ns", "6", "--R", "2", "--labels", "rows",
                              "--methods", "B1 oracle;B2 fixed", "--out", os.path.join(d, "r")],
                             check=True, env=env, capture_output=True, text=True).stdout
        assert "(16, 153)" in out and json.load(open(os.path.join(d, "r_run.json")))["grid_size"] == 16 * 153

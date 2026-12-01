"""Adapter that runs BARGAIN's released library (github.com/ucbepic/BARGAIN, commit 3502b1a) on cached labels.

Experiment #8 of experiments_plan_2026-11-28.md; the protocol is in results/bargain/PROTOCOL.md.

The library is imported by path from external/BARGAIN-3502b1a (or $BARGAIN_ROOT), without running its package
__init__.py, so models/GPTModels.py (the only module that imports `openai`) is never loaded. Before anything is
imported the process also drops OPENAI_API_KEY and ANTHROPIC_API_KEY, blocks `import openai` / `import anthropic`
and makes every socket connection raise: no model can be called. The library's own classes and methods run
unchanged; the adapter only supplies Proxy.proxy_func and Oracle.oracle_func, which look up cached scores and
labels by unit ID in plancert/workloads/.
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import os
import socket
import sys
import threading
import time
import types
from typing import Dict, List, Optional

# ---------------------------------------------------------------------- no model calls, by construction
for _k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(_k, None)
sys.modules["openai"] = None          # `import openai` now raises ImportError
sys.modules["anthropic"] = None


def _no_network(*_a, **_kw):
    raise RuntimeError("network access is disabled in the BARGAIN replay")


socket.socket.connect = _no_network
socket.socket.connect_ex = _no_network
socket.create_connection = _no_network

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PLANCERT = os.path.abspath(os.path.join(HERE, ".."))
PROJECT = os.path.abspath(os.path.join(PLANCERT, ".."))
BARGAIN_ROOT = os.environ.get("BARGAIN_ROOT") or os.path.join(PROJECT, "external", "BARGAIN-3502b1a")
BARGAIN_COMMIT = "3502b1a4ffa33ae5e5e99edecada8a127f222a58"
BARGAIN_FILES = ["process/BARGAIN_PR.py", "process/BARGAIN_P.py", "process/BARGAIN_R.py", "process/BARGAIN_A.py",
                 "bounds/betting_bounds.py", "sampler/wor_sampler.py", "models/AbstractModels.py"]


def _load_bargain():
    """Import BARGAIN's modules by path. A stub parent package points at the pinned source folder, so the absolute
    imports inside the library (`from BARGAIN.sampler.wor_sampler import ...`) resolve there and the package's
    __init__.py (which imports GPTModels and hence openai) is never executed. No .pyc files are written into the
    downloaded folder."""
    pkg_dir = os.path.join(BARGAIN_ROOT, "BARGAIN")
    if not os.path.isfile(os.path.join(pkg_dir, "process", "BARGAIN_PR.py")):
        raise SystemExit(f"BARGAIN source not found under {BARGAIN_ROOT}")
    sys.dont_write_bytecode = True
    stub = types.ModuleType("BARGAIN")
    stub.__path__ = [pkg_dir]
    sys.modules["BARGAIN"] = stub
    mods = {name: importlib.import_module(f"BARGAIN.process.{name}") for name in
            ("BARGAIN_PR", "BARGAIN_P", "BARGAIN_R", "BARGAIN_A")}
    am = importlib.import_module("BARGAIN.models.AbstractModels")
    for m in list(mods.values()) + [am]:
        if not os.path.abspath(m.__file__).startswith(os.path.abspath(pkg_dir)):
            raise SystemExit(f"{m.__name__} was not loaded from {pkg_dir}")
    if "BARGAIN.models.GPTModels" in sys.modules:
        raise SystemExit("GPTModels was imported")
    return ({k: getattr(v, k) for k, v in mods.items()}, am.Proxy, am.Oracle)


MODES, Proxy, Oracle = _load_bargain()


def source_hashes() -> Dict[str, str]:
    """SHA-256 of the library files used, to pin the exact code in the results."""
    out = {}
    for f in BARGAIN_FILES:
        with open(os.path.join(BARGAIN_ROOT, "BARGAIN", f), "rb") as fh:
            out[f] = hashlib.sha256(fh.read()).hexdigest()
    return out


# ---------------------------------------------------------------------- workloads (cached labels and scores)
YES_CUTOFF = 0.5          # PROTOCOL.md: answer yes iff s >= 0.5, confidence s (yes) or 1 - s (no), both workloads

WORKLOADS = {
    "W4": dict(file="workloads/W4/all/same_movie_same_verdict.csv", units="workloads/W4/all/units.csv",
               score="proxy_emb", stage_cost=0.0, ns=(1800, 7200, 14400),
               desc="W4 join (same_movie_same_verdict), MiniLM cosine proxy"),
    "W2_personal_attack": dict(file="workloads/W2/all/personal_attack.csv", units="workloads/W2/all/units.csv",
                               score="proxy_haiku", stage_cost=0.023354, ns=(400, 800, 1600),
                               desc="W2 filter personal_attack alone, Haiku proxy"),
    "W2_content_dispute": dict(file="workloads/W2/all/content_dispute.csv", units="workloads/W2/all/units.csv",
                               score="proxy_haiku", stage_cost=0.023354, ns=(400, 800, 1600),
                               desc="W2 filter content_dispute alone, Haiku proxy"),
}


class Workload:
    def __init__(self, name: str):
        spec = WORKLOADS[name]
        self.name = name
        self.spec = spec
        with open(os.path.join(PLANCERT, spec["units"]), newline="", encoding="utf8") as f:
            self.ids = [r["unit_id"] for r in csv.DictReader(f)]
        with open(os.path.join(PLANCERT, spec["file"]), newline="", encoding="utf8") as f:
            rows = {r["unit_id"]: r for r in csv.DictReader(f)}
        if len(rows) != len(self.ids) or set(rows) != set(self.ids):
            raise SystemExit(f"{name}: predicate file and units file disagree")
        self.score = {u: float(rows[u][spec["score"]]) for u in self.ids}
        self.label = {u: bool(int(float(rows[u]["oracle"]))) for u in self.ids}
        self.y = np.array([self.label[u] for u in self.ids], bool)
        self.s = np.array([self.score[u] for u in self.ids], float)
        if self.s.min() < 0 or self.s.max() > 1:
            raise SystemExit(f"{name}: scores outside [0, 1]")
        self.N = len(self.ids)
        self.stage_cost = spec["stage_cost"]


# ---------------------------------------------------------------------- Proxy and Oracle subclasses
class CachedProxy(Proxy):
    """proxy_func(unit_id) -> (answer, confidence in that answer), as the library's binary OpenAIProxy returns."""

    def __init__(self, wl: Workload, cutoff: float = YES_CUTOFF, max_workers: int = 20):
        super().__init__(verbose=False, max_workers=max_workers)
        self.wl = wl
        self.cutoff = cutoff
        self.calls = 0
        self._lock = threading.Lock()

    def proxy_func(self, data_record):
        s = self.wl.score[str(data_record)]
        yes = bool(s >= self.cutoff)
        with self._lock:
            self.calls += 1
        return yes, (s if yes else 1.0 - s)


class CachedOracle(Oracle):
    """oracle_func(unit_id, proxy_output) -> (proxy_output is correct, oracle label). Counts every call and tags it
    'label' (choosing thresholds) or 'exec' (the final oracle pass); see PROTOCOL.md."""

    def __init__(self, wl: Workload, mode: str, max_workers: int = 20):
        super().__init__(verbose=False, max_workers=max_workers)
        self.wl = wl
        self.mode = mode
        self.owner = None                  # the BARGAIN_* object, set after construction (for PR's t_P_)
        self.calls = {"label": 0, "exec": 0}
        self._phase = "label"
        self._lock = threading.Lock()

    def oracle_func(self, data_record, proxy_output):
        y = self.wl.label[str(data_record)]
        with self._lock:
            self.calls[self._phase] += 1
        return (proxy_output == y), y

    def get_pred(self, data_records, indxs=None):
        if self.mode == "A":
            self._phase = "exec"               # A labels through is_answer_correct; get_pred is its final pass
        elif self.mode == "PR":
            self._phase = "exec" if getattr(self.owner, "t_P_", None) is not None else "label"
        else:
            self._phase = "label"
        try:
            return super().get_pred(data_records, indxs)
        finally:
            self._phase = "label"

    def is_answer_correct(self, data_indxs, data_records, proxy_output_at_indxs):
        self._phase = "label"
        return super().is_answer_correct(data_indxs, data_records, proxy_output_at_indxs)


# ---------------------------------------------------------------------- one run
def run_one(wl: Workload, mode: str, seed: int, budget: Optional[int] = None, delta: float = 0.1,
            target: float = 0.9, max_workers: int = 20) -> dict:
    proxy = CachedProxy(wl, max_workers=max_workers)
    oracle = CachedOracle(wl, mode, max_workers=max_workers)
    records = list(wl.ids)
    t0 = time.time()
    extra = {}
    if mode == "PR":
        b = MODES["BARGAIN_PR"](proxy, oracle, delta=delta, target=target, verbose=False, seed=seed)
        oracle.owner = b
        out = b.process(records)
        yhat = np.zeros(wl.N, bool); yhat[np.asarray(out, int)] = True
        extra = dict(t_R=int(b.t_R_), t_P=int(b.t_P_), pr_reject_share=b.t_R_ / wl.N,
                     pr_oracle_share=(b.t_P_ - b.t_R_) / wl.N, pr_accept_share=(wl.N - b.t_P_) / wl.N)
    elif mode == "A":
        b = MODES["BARGAIN_A"](proxy, oracle, target=target, delta=delta, verbose=False, seed=seed)
        oracle.owner = b
        out, used = b.process(records, return_oracle_usage=True)
        yhat = np.asarray(out).astype(bool)
        extra = dict(a_proxy_share=1.0 - float(np.mean(used)))
    elif mode == "P":
        b = MODES["BARGAIN_P"](proxy, oracle, delta=delta, target=target, budget=budget, seed=seed)
        oracle.owner = b
        out = b.process(records)
        yhat = np.zeros(wl.N, bool); yhat[np.asarray(out, int)] = True
    elif mode == "R":
        b = MODES["BARGAIN_R"](proxy, oracle, delta=delta, target=target, budget=budget, seed=seed)
        oracle.owner = b
        out = b.process(records)
        yhat = np.zeros(wl.N, bool); yhat[np.asarray(out, int)] = True
    else:
        raise ValueError(mode)
    secs = time.time() - t0
    y = wl.y
    tp = int((yhat & y).sum()); kept = int(yhat.sum()); pos = int(y.sum())
    rec = tp / pos if pos else 1.0
    prec = tp / kept if kept else 1.0
    acc = float((yhat == y).mean())
    lab, ex = oracle.calls["label"], oracle.calls["exec"]
    calls = lab + ex
    cost = (calls + proxy.calls * wl.stage_cost) / wl.N
    own = {"PR": rec < target or prec < target, "P": prec < target, "R": rec < target, "A": acc < target}[mode]
    row = dict(workload=wl.name, method=f"BARGAIN_{mode}", budget=budget if budget is not None else "",
               seed=seed, recall=rec, precision=prec, accuracy=acc, kept=kept, tp=tp,
               own_violated=int(own), joint_met=int(rec >= target and prec >= target),
               labels=lab, exec_calls=ex, oracle_calls=calls, distinct_oracle_records=oracle.get_number_preds(),
               proxy_calls=proxy.calls, cost_ratio=cost, label_ratio=lab / wl.N, seconds=round(secs, 3))
    for k in ("t_R", "t_P", "pr_reject_share", "pr_oracle_share", "pr_accept_share", "a_proxy_share"):
        row[k] = extra.get(k, "")
    return row


RAW_FIELDS = ["workload", "method", "budget", "seed", "recall", "precision", "accuracy", "kept", "tp",
              "own_violated", "joint_met", "labels", "exec_calls", "oracle_calls", "distinct_oracle_records",
              "proxy_calls", "cost_ratio", "label_ratio", "seconds", "t_R", "t_P", "pr_reject_share",
              "pr_oracle_share", "pr_accept_share", "a_proxy_share"]


if __name__ == "__main__":
    # quick self-check: load, hash, one tiny run per mode on W2 personal_attack
    print(json.dumps(dict(root=BARGAIN_ROOT, hashes=source_hashes()), indent=1))
    wl = Workload("W2_personal_attack")
    for m, bud in (("PR", None), ("A", None), ("R", 400), ("P", 400)):
        print(run_one(wl, m, 0, bud))

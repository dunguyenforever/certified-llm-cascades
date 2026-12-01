"""Run BARGAIN's released library (commit 3502b1a) on the cached W2 and W4 labels: experiment #8.

    python scripts/run_bargain.py --workloads W4 --workers 5
    python scripts/run_bargain.py --workloads W2_personal_attack,W2_content_dispute --workers 5

One row per (workload, mode, budget, seed) is appended to results/bargain/bargain_raw.csv as runs finish, so an
interrupted run resumes where it stopped. BARGAIN_PR and BARGAIN_A have no budget and run once per seed;
BARGAIN_R and BARGAIN_P run with budget = n for each n of the workload. See results/bargain/PROTOCOL.md.
No model is called: scripts/bargain_adapter.py removes the API keys, blocks the openai/anthropic imports and every
socket connection before the library is loaded.
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import get_context

for _k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(_k, None)          # children inherit the cleaned environment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUTDIR = os.path.join(HERE, "..", "results", "bargain")

_WL = {}


def _work(task):
    import bargain_adapter as ba
    wl_name, mode, budget, seeds = task
    if wl_name not in _WL:
        _WL[wl_name] = ba.Workload(wl_name)
    wl = _WL[wl_name]
    rows = []
    for s in seeds:
        r = ba.run_one(wl, mode, s, budget)
        rows.append({k: (float(v) if hasattr(v, "dtype") else v) for k, v in r.items()})
    return task, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", default="W4,W2_personal_attack,W2_content_dispute")
    ap.add_argument("--modes", default="PR,A,R,P")
    ap.add_argument("--seeds", default="0-399")
    ap.add_argument("--block", type=int, default=20, help="seeds per task")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(OUTDIR, "bargain_raw.csv"))
    a = ap.parse_args()

    import bargain_adapter as ba
    lo, hi = (int(v) for v in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    done = set()
    if os.path.exists(a.out):
        with open(a.out, newline="", encoding="utf8") as f:
            for r in csv.DictReader(f):
                done.add((r["workload"], r["method"], r["budget"], int(r["seed"])))
    tasks = []
    for wl in a.workloads.split(","):
        for mode in a.modes.split(","):
            budgets = [None] if mode in ("PR", "A") else list(ba.WORKLOADS[wl]["ns"])
            for b in budgets:
                todo = [s for s in seeds if (wl, f"BARGAIN_{mode}", "" if b is None else str(b), s) not in done]
                for k in range(0, len(todo), a.block):
                    tasks.append((wl, mode, b, todo[k:k + a.block]))
    n_runs = sum(len(t[3]) for t in tasks)
    print(f"{n_runs} runs in {len(tasks)} tasks ({len(done)} already in {os.path.relpath(a.out, os.path.dirname(HERE)).replace(os.sep, '/')}); workers={a.workers}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta_path = os.path.join(os.path.dirname(os.path.abspath(a.out)), "bargain_run.json")
    meta = dict(bargain_repo="https://github.com/ucbepic/BARGAIN", bargain_commit=ba.BARGAIN_COMMIT,
                bargain_commit_date="2026-06-10 18:15:05 -0700", downloaded="2026-11-29",
                bargain_root=os.path.relpath(ba.BARGAIN_ROOT, os.path.join(HERE, "..", "..")),
                source_sha256=ba.source_hashes(), yes_cutoff=ba.YES_CUTOFF, delta=0.1, target=0.9,
                seeds=a.seeds, workloads={k: v for k, v in ba.WORKLOADS.items()},
                python=sys.version.split()[0], numpy=__import__("numpy").__version__)
    with open(meta_path, "w", encoding="utf8") as fh:
        json.dump(meta, fh, indent=2)
    if not tasks:
        return
    new_file = not os.path.exists(a.out)
    t0 = time.time()
    finished = 0
    with open(a.out, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=ba.RAW_FIELDS)
        if new_file:
            w.writeheader(); f.flush()
        with get_context("spawn").Pool(a.workers) as pool:
            for task, rows in pool.imap_unordered(_work, tasks):
                w.writerows(rows); f.flush()
                finished += len(rows)
                el = time.time() - t0
                print(f"[{el:7.0f}s] {task[0]} BARGAIN_{task[1]} budget={task[2]} seeds {task[3][0]}-{task[3][-1]} "
                      f"done ({finished}/{n_runs}, eta {el / finished * (n_runs - finished):.0f}s)", flush=True)
    print(f"all done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

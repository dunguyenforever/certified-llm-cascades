"""Merge the shards of one sharded replay (run_replay.py --shard k/K) into the files an unsharded run writes.

    python scripts/merge_shards.py results/H7H8/W2_HS_three 8

Reads <out>.s<k>_raw.csv and <out>.s<k>_run.json for k = 0..K-1 and writes <out>_raw.csv, <out>_summary.csv and
<out>_run.json. Raw rows are put back in the order of an unsharded run (n, then repetition, then method).
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plancert.replay import _write, summarize  # noqa: E402

NUM = {"n_cal": int, "rep": int, "violated": int, "fallback": int}


def conv(k, v):
    if k in NUM or k.startswith("viol_"):
        return int(v)
    try:
        return float(v)
    except ValueError:
        return v


def main():
    out, K = sys.argv[1], int(sys.argv[2])
    raw, runs = [], []
    for k in range(K):
        with open(f"{out}.s{k}_raw.csv", newline="", encoding="utf8") as f:
            raw += [{c: conv(c, v) for c, v in r.items()} for r in csv.DictReader(f)]
        runs.append(json.load(open(f"{out}.s{k}_run.json", encoding="utf8")))
    method_order = list(dict.fromkeys(r["method"] for r in raw))
    raw.sort(key=lambda r: (r["n_cal"], r["rep"], method_order.index(r["method"])))
    _write(out + "_raw.csv", raw)
    _write(out + "_summary.csv", summarize(raw))
    run = dict(runs[0])
    run["args"] = dict(run["args"], shard=None, out=out, shards=K)
    run["seconds"] = round(max(r["seconds"] for r in runs), 1)
    run["seconds_total_cpu"] = round(sum(r["seconds"] for r in runs), 1)
    run["hindsight_exec_cost_ratio"] = next((r["hindsight_exec_cost_ratio"] for r in runs
                                             if r["hindsight_exec_cost_ratio"] is not None), None)
    json.dump(run, open(out + "_run.json", "w", encoding="utf8"), indent=2)
    print(f"merged {K} shards: {len(raw)} raw rows -> {out}_raw.csv, _summary.csv, _run.json")


if __name__ == "__main__":
    main()

"""Where BARGAIN_PR spends its oracle calls, and a determinism check of the main runs (experiment #8).

    python scripts/bargain_pr_regions.py --workers 5

Re-runs BARGAIN_PR for every workload and seed in results/bargain/bargain_raw.csv. For each run it splits the
library's oracle calls by where the labeled record ends up in the final three-way cascade:
  below t_R (rejected region), [t_R, t_P) (the oracle region, whose labels are the execution), and [t_P, N)
  (accepted by the proxy), plus how many known negatives the accepted region still returns.
Calls outside [t_R, t_P) are the certificate's overhead beyond the cascade's own oracle work. The sorted order is
reconstructed exactly as BARGAIN_PR.process computes it (x = a c + (1 - a)(1 - c), np.argsort), and the script
checks that every record in [t_R, t_P) was labeled. It also checks that recall, precision and oracle calls equal
the main run's row (same seed). Writes results/bargain/bargain_pr_regions.csv. No model calls.
"""
import argparse
import csv
import os
import sys
from multiprocessing import get_context

for _k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(_k, None)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "results", "bargain")
FIELDS = ["workload", "seed", "t_R", "t_P", "calls_below_tR", "calls_oracle_region", "calls_accept_region",
          "known_neg_accepted", "region_fully_labeled", "matches_main_run"]
_WL = {}


def _work(task):
    import numpy as np
    import bargain_adapter as ba
    wl_name, seeds, main = task
    if wl_name not in _WL:
        _WL[wl_name] = ba.Workload(wl_name)
    wl = _WL[wl_name]
    rows = []
    for s in seeds:
        proxy = ba.CachedProxy(wl)
        oracle = ba.CachedOracle(wl, "PR")
        b = ba.MODES["BARGAIN_PR"](proxy, oracle, delta=0.1, target=0.9, verbose=False, seed=s)
        oracle.owner = b
        out = b.process(list(wl.ids))
        idx = np.arange(wl.N)
        preds = np.array([proxy.preds_dict[i][0] for i in idx])
        scores = np.array([proxy.preds_dict[i][1] for i in idx])
        x = preds * scores + (1 - preds) * (1 - scores)
        pos_of = np.empty(wl.N, int)
        pos_of[np.argsort(x)] = idx
        lab = np.fromiter((int(k) for k in oracle.preds_dict), int)
        lp = pos_of[lab]
        tR, tP = int(b.t_R_), int(b.t_P_)
        in_reg = int(((lp >= tR) & (lp < tP)).sum())
        acc_lab = lab[lp >= tP]
        yhat = np.zeros(wl.N, bool); yhat[np.asarray(out, int)] = True
        tp = int((yhat & wl.y).sum()); kept = int(yhat.sum()); pos = int(wl.y.sum())
        rec = tp / pos; prec = tp / kept if kept else 1.0
        m = main.get(s)
        same = (m is not None and abs(float(m["recall"]) - rec) < 1e-12 and abs(float(m["precision"]) - prec) < 1e-12
                and int(m["oracle_calls"]) == len(lab) and int(m["t_R"]) == tR and int(m["t_P"]) == tP)
        rows.append(dict(workload=wl_name, seed=s, t_R=tR, t_P=tP, calls_below_tR=int((lp < tR).sum()),
                         calls_oracle_region=in_reg, calls_accept_region=int((lp >= tP).sum()),
                         known_neg_accepted=int((~wl.y[acc_lab]).sum()), region_fully_labeled=int(in_reg == tP - tR),
                         matches_main_run=int(same)))
    return task[0], rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--workloads", default=None, help="comma-separated subset (default: all in bargain_raw.csv)")
    a = ap.parse_args()
    path = os.path.join(OUT, "bargain_pr_regions.csv")
    out = list(csv.DictReader(open(path, encoding="utf8"))) if os.path.exists(path) else []
    have = {(r["workload"], int(r["seed"])) for r in out}
    keep = set(a.workloads.split(",")) if a.workloads else None
    main_rows = {}
    for r in csv.DictReader(open(os.path.join(OUT, "bargain_raw.csv"), encoding="utf8")):
        if None in r.values():
            continue                          # a line still being written by run_bargain.py
        if r["method"] == "BARGAIN_PR" and (keep is None or r["workload"] in keep):
            if (r["workload"], int(r["seed"])) not in have:
                main_rows.setdefault(r["workload"], {})[int(r["seed"])] = r
    tasks = []
    for wl, d in main_rows.items():
        seeds = sorted(d)
        for k in range(0, len(seeds), a.block):
            blk = seeds[k:k + a.block]
            tasks.append((wl, blk, {s: d[s] for s in blk}))
    print(f"{sum(len(t[1]) for t in tasks)} runs to do ({len(out)} already in {os.path.relpath(path, os.path.dirname(HERE)).replace(os.sep, '/')})", flush=True)
    if tasks:
        with get_context("spawn").Pool(a.workers) as pool:
            for wl, rows in pool.imap_unordered(_work, tasks):
                out += rows
                print(f"{wl}: {len(out)} runs done", flush=True)
    out.sort(key=lambda r: (r["workload"], int(r["seed"])))
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(out)
    out = list(csv.DictReader(open(path, encoding="utf8")))
    for wl in sorted({r["workload"] for r in out}):
        rr = [r for r in out if r["workload"] == wl]
        print(wl, "runs", len(rr), "all match main run:", all(int(r["matches_main_run"]) for r in rr),
              "oracle region always fully labeled:", all(int(r["region_fully_labeled"]) for r in rr), flush=True)


if __name__ == "__main__":
    main()

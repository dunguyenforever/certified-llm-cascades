"""W6 planning simulation (amendments/2026-11-29_W6.md): both arms on semi-synthetic universes fitted to the pilot.

    python scripts/sim_w6_pilot.py --sims 4 --R 100 --out results/W6/pilot_sim

For each simulation s = 0..S-1, `make_synthetic.py pilotfit` builds data/W6sim/s<s>_2s (MiniLM -> Opus) and
data/W6sim/s<s>_3s (MiniLM -> Haiku -> Opus) with the same simulated labels (s = 0 uses the pilot as is; s >= 1 a
bootstrap resample of the pilot pairs), and `run_replay.py` replays both at n = 1,800, 7,200 and 14,400: the 2s arm on
W4's `join` grid, the 3s arm on `join+three` (MiniLM on `join`, Haiku on H7's `three`). The summary gives, per arm and
n, PlanCert K = 8's certification rate (1 - oracle fallback) and mean total cost over the simulations.
Everything here is semi-synthetic, for setting X and Y before the full pass; nothing is a result on W6.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = {"2s": ("emb", "join"), "3s": ("emb,haiku", "join+three")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default=os.path.join(ROOT, "data", "W6_run", "pilot_fit.npz"))
    ap.add_argument("--sims", type=int, default=4)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--ns", default="1800,7200,14400")
    ap.add_argument("--methods", default="B1 oracle;B4 even split;B7 grid LTT;PlanCert frontier K=8")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "W6", "pilot_sim"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    py = sys.executable
    jobs = []
    for s in range(a.sims):
        for arm, (stages, grid) in ARMS.items():
            # The scripts run from ROOT with paths relative to it, so logs and *_run.json files hold no absolute path.
            uni = f"data/W6sim/s{s}_{arm}"
            cmd = [py, os.path.join(HERE, "make_synthetic.py"), "pilotfit", uni, "--fit", os.path.abspath(a.fit),
                   "--stages", stages, "--seed", str(20261129 + s)] + (["--bootstrap"] if s else [])
            subprocess.run(cmd, check=True, env=env, cwd=ROOT)
            out = os.path.join(a.out, f"s{s}_{arm}")
            rel_out = os.path.relpath(os.path.abspath(out), ROOT).replace(os.sep, "/")
            jobs.append((s, arm, out, [py, os.path.join(HERE, "run_replay.py"), uni, "--grid", grid, "--ns", a.ns,
                                       "--R", str(a.R), "--K", "8", "--methods", a.methods,
                                       "--seed", str(20261105 + s), "--out", rel_out]))
    t0 = time.time()
    running, queue = [], list(jobs)
    while queue or running:
        while queue and len(running) < a.jobs:
            s, arm, out, cmd = queue.pop(0)
            running.append((subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=open(out + ".log", "w"),
                                             stderr=subprocess.STDOUT),
                            s, arm, out))
        time.sleep(5)
        for j in list(running):
            if j[0].poll() is not None:
                if j[0].returncode:
                    raise SystemExit(f"replay failed: {j[3]}.log")
                running.remove(j)
                print(f"done s{j[1]} {j[2]} after {time.time() - t0:.0f}s", flush=True)
    rows = []
    for s, arm, out, _ in jobs:
        run = json.load(open(out + "_run.json", encoding="utf8"))
        for r in csv.DictReader(open(out + "_summary.csv", encoding="utf8")):
            rows.append(dict(sim=s, arm=arm, n=int(r["n_cal"]), method=r["method"],
                             cert=1 - float(r["oracle_fallback"]), cost=float(r["mean_cost_ratio"]),
                             viol=float(r["violation_rate"]), hindsight=run["hindsight_exec_cost_ratio"]))
    with open(os.path.join(a.out, "pilot_sim_rows.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# W6 planning simulation (semi-synthetic; not a result on W6)", "",
             f"{a.sims} simulated universes per arm (s0 = the pilot as is, s1.. = bootstrap resamples of the pilot), "
             f"R = {a.R} replays each, n = {a.ns}.", "",
             "| arm | n | method | certified (mean, min, max over sims) | total cost / B1 (mean, min, max) | "
             "violation (max) |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for n in [int(v) for v in a.ns.split(",")]:
            for m in a.methods.split(";"):
                rr = [r for r in rows if r["arm"] == arm and r["n"] == n and r["method"] == m]
                if not rr:
                    continue
                c = [r["cert"] for r in rr]; k = [r["cost"] for r in rr]
                lines.append(f"| {arm} | {n} | {m} | {sum(c) / len(c):.3f} ({min(c):.3f}, {max(c):.3f}) | "
                             f"{sum(k) / len(k):.3f} ({min(k):.3f}, {max(k):.3f}) | {max(r['viol'] for r in rr):.3f} |")
    hs = {arm: [r["hindsight"] for r in rows if r["arm"] == arm and r["method"] == rows[0]["method"]]
          for arm in ARMS}
    lines += ["", "Hindsight-best execution cost of the grid (per simulated universe): " +
              "; ".join(f"{arm}: " + ", ".join(f"{v:.3f}" for v in sorted(set(h)) if v is not None)
                        for arm, h in hs.items())]
    open(os.path.join(a.out, "SUMMARY.md"), "w", encoding="utf8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

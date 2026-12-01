"""H12 (amendments/2026-11-29_weak_proxy.md): before scoring, the current code must reproduce rows of the frozen
Haiku replay (results/W2_fine_raw.csv), because the arms are paired with that replay.

    python -I results/nano_proxy/check_pairing.py     # writes pairing_check.txt; exit status 1 on any mismatch

Re-runs repetitions 0 and 200 at each n (shard 0/200 of the same stream) on data/W2 with the replay settings of H11
and compares every method's recall, precision, violation, execution cost, label cost, cost ratio and fallback.
"""
import csv
import glob
import hashlib
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
METHODS = "B1 oracle;B2 fixed;B4 even split;B6 posterior;B7 grid LTT;PlanCert frontier K=8;PlanCert frontier K=16"
COLS = ["recall", "precision", "violated", "exec_cost", "label_cost", "cost_ratio", "fallback"]
CODE = ["plancert/*.py", "scripts/run_replay.py"]


def rows(path):
    with open(path, newline="", encoding="utf8") as f:
        return {(int(r["n_cal"]), int(r["rep"]), r["method"]): r for r in csv.DictReader(f)}


def main():
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "check")
        subprocess.run([sys.executable, "-I", os.path.join(ROOT, "scripts", "run_replay.py"),
                        os.path.join(ROOT, "data", "W2"), "--grid", "fine", "--ns", "400,800,1600", "--R", "400",
                        "--seed", "20261105", "--K", "8,16", "--methods", METHODS, "--shard", "0/200", "--out", out],
                       check=True, stdout=subprocess.DEVNULL)
        new = rows(out + "_raw.csv")
    old = rows(os.path.join(ROOT, "results", "W2_fine_raw.csv"))
    bad = [(k, c, old[k][c], new[k][c]) for k in new for c in COLS if float(new[k][c]) != float(old[k][c])]
    hashes = []
    for pat in CODE:
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            with open(p, "rb") as f:
                hashes.append(f"  {hashlib.sha256(f.read()).hexdigest()[:16]}  {os.path.relpath(p, ROOT)}")
    lines = [f"pairing check {time.strftime('%Y-%m-%d %H:%M')}: {len(new)} rows (reps 0 and 200 at n = 400, 800, "
             f"1600; {METHODS.count(';') + 1} methods) re-run with the current code and compared with "
             f"results/W2_fine_raw.csv on {', '.join(COLS)}",
             f"mismatches: {len(bad)}" + "".join(f"\n  {k} {c}: {a} -> {b}" for k, c, a, b in bad[:20]),
             "result: " + ("PASS" if not bad and new else "FAIL"),
             f"seconds: {time.time() - t0:.0f}", "code used (sha256, first 16 hex):"] + hashes
    with open(os.path.join(HERE, "pairing_check.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:4]))
    sys.exit(0 if not bad and new else 1)


if __name__ == "__main__":
    main()

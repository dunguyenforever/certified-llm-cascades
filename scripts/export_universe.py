"""Export a cached universe to the CSV + spec format that scripts/build_universe.py reads (IDs, labels, scores only).

    python scripts/export_universe.py data/W2_weak workloads/W2/all_weak --units workloads/W2/all/units.csv \
        --score-name proxy_minilm_lr

The unit IDs come from --units (one column `unit_id`, in the universe's order). Scores are written with enough digits
to round-trip their float32 values, so building the export again gives identical arrays (checked at the end).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from plancert import Universe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("universe")
    ap.add_argument("out")
    ap.add_argument("--units", required=True)
    ap.add_argument("--score-name", default="proxy", help="column name prefix for the proxy stages")
    a = ap.parse_args()
    U = Universe.load(a.universe)
    units = [r["unit_id"] for r in csv.DictReader(open(a.units, newline="", encoding="utf8"))]
    if len(units) != U.N:
        raise SystemExit(f"{a.units} has {len(units)} units, the universe {U.N}")
    os.makedirs(a.out, exist_ok=True)
    shutil.copyfile(a.units, os.path.join(a.out, "units.csv"))
    preds = []
    for p in U.predicates:
        S = p.scores.shape[1]
        cols = [a.score_name] if S == 1 else [f"{a.score_name}_{k + 1}" for k in range(S)]
        with open(os.path.join(a.out, p.name + ".csv"), "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["unit_id", "oracle"] + cols + (["oracle2"] if p.oracle2 is not None else []))
            for i, u in enumerate(units):
                w.writerow([u, int(p.oracle[i])] + [repr(float(v)) for v in p.scores[i]]
                           + ([int(p.oracle2[i])] if p.oracle2 is not None else []))
        preds.append(dict(name=p.name, file=p.name + ".csv", oracle_column="oracle", score_columns=cols,
                          stage_costs=[float(c) for c in p.stage_costs], oracle_cost=float(p.oracle_cost),
                          oracle2_column="oracle2" if p.oracle2 is not None else None))
    spec = dict(name=U.name, units="units.csv", notes=U.meta.get("notes", {}), predicates=preds)
    json.dump(spec, open(os.path.join(a.out, "spec.json"), "w", encoding="utf8"), indent=2)

    tmp = tempfile.mkdtemp()
    try:
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_universe.py"),
                        os.path.join(a.out, "spec.json"), tmp], check=True, stdout=subprocess.DEVNULL)
        V = Universe.load(tmp)
        same = all(np.array_equal(p.oracle, q.oracle) and np.array_equal(p.scores.astype(np.float32),
                                                                         q.scores.astype(np.float32))
                   for p, q in zip(U.predicates, V.predicates))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {a.out}: N={U.N}, predicates={[p.name for p in U.predicates]}; rebuild identical: {same}")
    if not same:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

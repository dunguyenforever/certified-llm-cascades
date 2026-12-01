"""Build a universe cache from model outputs stored as CSV, one file per predicate.

    python scripts/build_universe.py spec.json data/W2

spec.json:
{
  "name": "W2 reviews two filters",
  "units": "units.csv",                       # one column `unit_id`: the universe, in a fixed order
  "notes": {"dataset": "...", "license": "...", "oracle_model": "...", "date": "..."},
  "predicates": [                             # in execution order
    {"name": "is_positive", "file": "is_positive.csv", "oracle_column": "oracle",
     "score_columns": ["proxy_small"], "stage_costs": [0.02], "oracle_cost": 1.0,
     "oracle2_column": null}
  ]
}
Each predicate CSV has `unit_id`, the oracle output (0/1), one score column per proxy stage (in [0,1], in stage
order) and optionally a second oracle run. For a join, unit_id identifies a pair and a one-sided predicate is
repeated for every pair that contains the row. Costs are per call, in any unit (e.g. dollars or oracle-call equivalents).

Optional per predicate: "broadcast": {"sep": "_", "part": 0}. The predicate CSV then has one line per row (its
unit_id is a row id, e.g. L007), and each pair unit u reads the row u.split(sep)[part]; the predicate is stored per
pair with `groups` = the row's position in the CSV (see plancert/universe.py). Its costs in the spec are per pair.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plancert import Predicate, Universe  # noqa: E402


def read_csv(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    spec_path, out = sys.argv[1], sys.argv[2]
    base = os.path.dirname(os.path.abspath(spec_path))
    spec = json.load(open(spec_path, encoding="utf8"))
    units = [r["unit_id"] for r in read_csv(os.path.join(base, spec["units"]))]
    pos = {u: i for i, u in enumerate(units)}
    if len(pos) != len(units):
        raise SystemExit("duplicate unit_id in units file")
    preds = []
    for p in spec["predicates"]:
        rows = read_csv(os.path.join(base, p["file"]))
        N = len(units)
        groups = None
        if p.get("broadcast"):
            b = p["broadcast"]
            row_pos = {r["unit_id"]: k for k, r in enumerate(rows)}
            groups = np.array([row_pos[u.split(b["sep"])[b["part"]]] for u in units], dtype=np.int64)
            per_row = rows
            rows = [dict(per_row[g], unit_id=u) for u, g in zip(units, groups)]
        orc = np.full(N, -1); sc = np.full((N, len(p["score_columns"])), np.nan)
        o2 = np.full(N, -1) if p.get("oracle2_column") else None
        for r in rows:
            i = pos[r["unit_id"]]
            orc[i] = int(float(r[p["oracle_column"]]))
            sc[i] = [float(r[c]) for c in p["score_columns"]]
            if o2 is not None:
                o2[i] = int(float(r[p["oracle2_column"]]))
        missing = int((orc < 0).sum())
        if missing:
            raise SystemExit(f"{p['name']}: {missing} units have no oracle output; the replay needs every unit")
        if np.isnan(sc).any() or sc.min() < 0 or sc.max() > 1:
            raise SystemExit(f"{p['name']}: scores missing or outside [0, 1]")
        preds.append(Predicate(p["name"], orc.astype(bool), sc, p["stage_costs"], p["oracle_cost"],
                               oracle2=None if o2 is None else o2.astype(bool), groups=groups))
    U = Universe(spec["name"], preds, meta=dict(notes=spec.get("notes", {}), units_file=spec["units"]))
    U.save(out)
    print(f"wrote {out}: N={U.N}, |Y*|={int(U.y_star().sum())}, predicates={[p.name for p in preds]}")


if __name__ == "__main__":
    main()

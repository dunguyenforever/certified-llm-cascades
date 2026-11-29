"""Score H13 on W6 (amendments/2026-11-29_W6.md) from the replay CSVs, the universes and the export.

    python scripts/score_w6.py      -> results/W6/H13_scores.txt and results/W6/H13_scores.json (also printed)

H13 (a) In both arms, at every n, each PlanCert method run (frontier K = 8, K = 16, fixed-seq IUT) violates at a rate
        <= delta + 2 SE = 0.130 at R = 400 (the H1 rule).
H13 (b) In the MiniLM -> Haiku -> Opus arm, at every n, PlanCert K = 8 certifies (no oracle fallback) in at least
        X_CERT of the runs, and its mean total cost is at most Y_COST of B1 with the upper end of the 95% bootstrap
        interval (percentile, 10,000 resamples over the runs, seed 20261105) below Y_COST.
H13 (c) In the MiniLM -> Opus arm at n = 1,800, PlanCert K = 8 certifies in more runs than on W4 (results/W4_join_raw.csv).
Reported regardless: every cell, the same-movie reference plan (Opus on every same-movie pair, all other pairs
rejected, no labels), paired differences between the arms (both replays draw the same samples), savings against
B4 and B7, the cost split, agreement with the gold labels, and the dollars spent.
"""
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from plancert import Universe  # noqa: E402
from plancert.replay import paired_bootstrap, wilson  # noqa: E402

RES = os.environ.get("W6_RES", os.path.join(ROOT, "results", "W6"))          # overridable for a dry run
DATA = os.environ.get("W6_DATA", os.path.join(ROOT, "data"))
ARMS = {"2s": ("MiniLM -> Opus", os.path.join(RES, "W6_2s_join"), os.path.join(DATA, "W6_2s")),
        "3s": ("MiniLM -> Haiku -> Opus", os.path.join(RES, "W6_3s_join_three"), os.path.join(DATA, "W6_3s"))}
HEAD = "PlanCert frontier K=8"
PLANCERT = ("PlanCert frontier K=8", "PlanCert frontier K=16", "PlanCert fixed-seq IUT")
X_CERT = 0.85    # fixed by the user in amendments/2026-11-29_W6.md (fraction of runs)
Y_COST = 0.40    # fixed by the user in amendments/2026-11-29_W6.md (fraction of B1)
DELTA = 0.1
BOOT = dict(B=10_000, seed=20261105)
EXPORT = os.environ.get("W6_EXPORT", os.path.join(ROOT, "workloads", "W6", "all", "same_movie_same_verdict.csv"))


def load(base):
    summ = list(csv.DictReader(open(base + "_summary.csv", encoding="utf8")))
    raw = list(csv.DictReader(open(base + "_raw.csv", encoding="utf8")))
    run = json.load(open(base + "_run.json", encoding="utf8"))
    return summ, raw, run


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe))


def main():
    if X_CERT is None or Y_COST is None:
        raise SystemExit("set X_CERT and Y_COST to the values fixed in amendments/2026-11-29_W6.md")
    out, J = [], {"X_CERT": X_CERT, "Y_COST": Y_COST}
    data = {arm: load(base) for arm, (_, base, _) in ARMS.items()}
    R = int(data["2s"][0][0]["runs"])
    bound = DELTA + 2 * math.sqrt(DELTA * (1 - DELTA) / R)
    ns = sorted({int(r["n_cal"]) for r in data["2s"][0]})
    by = {arm: defaultdict(list) for arm in ARMS}
    for arm, (summ, raw, run) in data.items():
        for r in raw:
            by[arm][(r["method"], int(r["n_cal"]))].append(r)
    for arm in ARMS:
        for k in by[arm]:
            by[arm][k].sort(key=lambda r: int(r["rep"]))
    U = {arm: Universe.load(path) for arm, (_, _, path) in ARMS.items()}
    N = U["2s"].N
    out.append(f"W6 Rotten Tomatoes reviews join: N = {N}, R = {R}, n = {ns}; "
               f"|Y*| = {int(U['2s'].y_star().sum())} (Opus yes), pi = {U['2s'].y_star().mean():.4f}")
    for arm, (label, _, _) in ARMS.items():
        run = data[arm][2]
        out.append(f"  {arm} = {label}: grid {run['args']['grid']} ({run['grid_size']} plans), hindsight-best execution "
                   f"cost {run['hindsight_exec_cost_ratio']:.4f} of B1; stage costs "
                   f"{U[arm].predicates[0].stage_costs}")

    # ---------------------------------------------------------------- (a)
    out.append("")
    out.append(f"H13 (a): every PlanCert cell, both arms, violation rate <= {bound:.3f}")
    worst = {}
    ok_a = True
    for arm in ARMS:
        cells = [r for r in data[arm][0] if r["method"] in PLANCERT]
        w = max(cells, key=lambda r: float(r["violation_rate"]))
        worst[arm] = dict(method=w["method"], n=int(w["n_cal"]), rate=float(w["violation_rate"]),
                          wilson=[float(w["wilson_lo"]), float(w["wilson_hi"])])
        ok_a &= all(float(r["violation_rate"]) <= bound for r in cells)
        out.append(f"  {arm}: {len(cells)} cells; worst {float(w['violation_rate']):.4f} "
                   f"[{float(w['wilson_lo']):.3f}, {float(w['wilson_hi']):.3f}] ({w['method']}, n = {w['n_cal']})")
    out.append("  -> " + ("PASS" if ok_a else "FAIL"))
    J["a"] = dict(bound=bound, worst=worst, verdict="PASS" if ok_a else "FAIL")

    # ---------------------------------------------------------------- (b)
    out.append("")
    out.append(f"H13 (b): 3s arm, {HEAD}, every n: certified in >= {X_CERT:.0%} of runs and bootstrap upper end of the "
               f"mean total cost < {Y_COST}")
    ok_b = True
    J["b"] = {}
    for n in ns:
        rows = by["3s"][(HEAD, n)]
        cert = 1 - np.array([int(r["fallback"]) for r in rows])
        c = np.array([float(r["cost_ratio"]) for r in rows])
        m, lo, hi = paired_bootstrap(c, np.zeros_like(c), **BOOT)
        ok = cert.mean() >= X_CERT and hi < Y_COST
        ok_b &= ok
        J["b"][n] = dict(certified=float(cert.mean()), certified_runs=int(cert.sum()), mean_cost=m, ci=[lo, hi],
                         verdict="PASS" if ok else "FAIL")
        out.append(f"  n = {n:6d}: certified {int(cert.sum())}/{len(rows)} = {cert.mean():.3f}; mean total cost {m:.4f} "
                   f"[{lo:.4f}, {hi:.4f}] -> " + ("pass" if ok else "fail"))
    out.append("  -> " + ("PASS" if ok_b else "FAIL"))
    J["b"]["verdict"] = "PASS" if ok_b else "FAIL"

    # ---------------------------------------------------------------- (c)
    out.append("")
    w4 = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "W4_join_raw.csv"), encoding="utf8"))
          if r["method"] == HEAD and int(r["n_cal"]) == 1800]
    w4c = sum(1 - int(r["fallback"]) for r in w4)
    rows = by["2s"][(HEAD, 1800)]
    w6c = sum(1 - int(r["fallback"]) for r in rows)
    ok_c = w6c / len(rows) > w4c / len(w4)        # at R = 400 on both: more than 135 of the 400 runs
    lo4, hi4 = wilson(w4c, len(w4))
    lo6, hi6 = wilson(w6c, len(rows))
    out.append(f"H13 (c): 2s arm, {HEAD}, n = 1,800: certified runs above W4's")
    out.append(f"  W6: {w6c}/{len(rows)} = {w6c / len(rows):.3f} [{lo6:.3f}, {hi6:.3f}]; "
               f"W4: {w4c}/{len(w4)} = {w4c / len(w4):.4f} [{lo4:.3f}, {hi4:.3f}] -> " + ("PASS" if ok_c else "FAIL"))
    J["c"] = dict(w6=[w6c, len(rows)], w4=[w4c, len(w4)], wilson_w6=[lo6, hi6], wilson_w4=[lo4, hi4],
                  verdict="PASS" if ok_c else "FAIL")

    # ---------------------------------------------------------------- reported regardless
    out.append("")
    out.append("Reported regardless")
    ex = list(csv.DictReader(open(EXPORT, encoding="utf8")))
    o = np.array([int(r["oracle"]) for r in ex]).astype(bool)
    g = np.array([int(r["gold"]) for r in ex]).astype(bool)
    s = np.array([int(r["same_movie"]) for r in ex]).astype(bool)
    hk = np.array([float(r["proxy_haiku"]) for r in ex])
    em = np.array([float(r["proxy_emb"]) for r in ex])
    from sklearn.metrics import roc_auc_score
    kept = s & o
    ref = dict(cost=float(s.mean()), recall=float(kept.sum() / o.sum()), precision=1.0,
               recall_vs_gold=float((kept & g).sum() / g.sum()), precision_vs_gold=float((kept & g).sum() / kept.sum()))
    J["same_movie_plan"] = ref
    out.append(f"  same-movie reference plan (Opus on every same-movie pair, all others rejected, no labels): cost "
               f"{ref['cost']:.4f} of B1; recall {ref['recall']:.4f}, precision 1 against Opus; against gold "
               f"recall {ref['recall_vs_gold']:.4f}, precision {ref['precision_vs_gold']:.4f}")
    agree = dict(agree=float((o == g).mean()), kappa=kappa(o, g), TP=int((o & g).sum()), FP=int((o & ~g).sum()),
                 FN=int((~o & g).sum()), TN=int((~o & ~g).sum()), opus_yes_different_movie=int((o & ~s).sum()),
                 opus_pi=float(o.mean()), gold_pi=float(g.mean()), opus_within_movie=float(o[s].mean()))
    J["opus_vs_gold"] = agree
    out.append(f"  Opus vs gold: agree {agree['agree']:.4f}, kappa {agree['kappa']:.3f}; TP {agree['TP']} FP {agree['FP']} "
               f"FN {agree['FN']} TN {agree['TN']}; Opus yes on different-movie pairs {agree['opus_yes_different_movie']}; "
               f"pi Opus {agree['opus_pi']:.4f}, gold {agree['gold_pi']:.4f}; Opus within a movie "
               f"{agree['opus_within_movie']:.3f}")
    auc = dict(haiku_all=float(roc_auc_score(o, hk)), haiku_within_movie=float(roc_auc_score(o[s], hk[s])),
               minilm_all=float(roc_auc_score(o, em)), minilm_within_movie=float(roc_auc_score(o[s], em[s])),
               minilm_same_vs_different=float(roc_auc_score(s, em)))
    J["auc_vs_opus"] = auc
    out.append("  AUC against Opus: " + ", ".join(f"{k} {v:.4f}" for k, v in auc.items()))
    for n in ns:
        r2 = by["2s"][(HEAD, n)]; r3 = by["3s"][(HEAD, n)]
        assert [int(r["rep"]) for r in r2] == [int(r["rep"]) for r in r3]
        c2 = np.array([float(r["cost_ratio"]) for r in r2]); c3 = np.array([float(r["cost_ratio"]) for r in r3])
        m, lo, hi = paired_bootstrap(c3, c2, **BOOT)
        J.setdefault("3s_minus_2s", {})[n] = dict(mean=m, ci=[lo, hi])
        out.append(f"  n = {n:6d}: {HEAD} 3s - 2s total cost {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (paired, same samples)")
    for arm in ARMS:
        for n in ns:
            h = np.array([float(r["cost_ratio"]) for r in by[arm][(HEAD, n)]])
            for base in ("B4 even split", "B7 grid LTT"):
                b = np.array([float(r["cost_ratio"]) for r in by[arm][(base, n)]])
                sav = (b - h) / b
                m, lo, hi = paired_bootstrap(sav, np.zeros_like(sav), **BOOT)
                J.setdefault("saving", {}).setdefault(arm, {}).setdefault(n, {})[base] = dict(mean=m, ci=[lo, hi])
                out.append(f"  {arm} n = {n:6d}: saving of {HEAD} over {base} (B - P)/B {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for arm in ARMS:
        for n in ns:
            rows = by[arm][(HEAD, n)]
            exe = np.mean([float(r["exec_cost"]) for r in rows]) / N
            lab = np.mean([float(r["label_cost"]) for r in rows]) / N
            J.setdefault("split", {}).setdefault(arm, {})[n] = dict(exec=exe, labels=lab, label_share=lab / (exe + lab))
            out.append(f"  {arm} n = {n:6d}: {HEAD} execution {exe:.4f} + labels {lab:.4f} of B1; label share "
                       f"{lab / (exe + lab):.1%}")
    out.append("")
    out.append("Every cell: mean total cost / B1, violation rate [Wilson 95%] against Opus, against gold, fallback")
    for arm in ARMS:
        for n in ns:
            for r in data[arm][0]:
                if int(r["n_cal"]) == n:
                    out.append(f"  {arm} n={n:6d} {r['method']:26s} cost {float(r['mean_cost_ratio']):.4f}  viol "
                               f"{float(r['violation_rate']):.4f} [{float(r['wilson_lo']):.3f}, {float(r['wilson_hi']):.3f}]"
                               f"  gold {float(r.get('viol_run2_rate', 'nan')):.4f}  fallback {float(r['oracle_fallback']):.3f}")
    J["cells"] = {arm: data[arm][0] for arm in ARMS}
    text = "\n".join(out)
    open(os.path.join(RES, "H13_scores.txt"), "w", encoding="utf8").write(text + "\n")
    json.dump(J, open(os.path.join(RES, "H13_scores.json"), "w", encoding="utf8"), indent=2)
    print(text)


if __name__ == "__main__":
    main()

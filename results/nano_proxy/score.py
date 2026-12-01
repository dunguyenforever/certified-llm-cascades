"""Score H12 (amendments/2026-11-29_weak_proxy.md): W2 with gpt-5-nano as the proxy, two arms judged separately.

    python -I results/nano_proxy/score.py      # writes results/nano_proxy/scores.txt and SUMMARY.md

Reads data/W2 (the Haiku universe of tab:w2), data/W2_nano_low and data/W2_nano_min, the frozen Haiku replay
results/W2_fine_*, the arm replays results/nano_proxy/W2_nano_{low,min}_fine_*, H11's replay in results/gpt_proxy/
(context only), and the run records in data/W2_nano_{low,min}_run/ (calls, tokens, dollars; no conversation text).
The arms and Haiku share seed 20261105, n, R, N and unit order, so repetition r at n draws the same units and costs are
paired. Intervals: percentile bootstrap, 10^4 resamples, seed 20261105. results/nano_proxy/notes.md, if present, is
appended to SUMMARY.md.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plancert import Universe  # noqa: E402
from plancert.replay import paired_bootstrap, wilson  # noqa: E402
from make_w2_h7h8 import auc  # noqa: E402

NS, BOUND, TAU, B, SEED, GAP = [400, 800, 1600], 0.130, 0.9, 10_000, 20261105, 0.05
TOL = 1e-6                              # scores are k/100 stored as float32: 0.95 is stored as 0.94999999
PC = "PlanCert frontier K=8"
METHODS = ["B1 oracle", "B2 fixed", "B4 even split", "B6 posterior", "B7 grid LTT", PC, "PlanCert frontier K=16"]
ARMS = {"low": dict(data="data/W2_nano_low", replay="results/nano_proxy/W2_nano_low_fine",
                    wl="workloads/W2/all_nano_low"),
        "minimal": dict(data="data/W2_nano_min", replay="results/nano_proxy/W2_nano_min_fine",
                        wl="workloads/W2/all_nano_min")}
HAIKU = dict(data="data/W2", replay="results/W2_fine", wl="workloads/W2/all")
LUNA = dict(data="data/W2_gptproxy", replay="results/gpt_proxy/W2_gptproxy_fine", wl="workloads/W2/all_gptproxy")


def p(rel):
    return os.path.join(ROOT, *rel.split("/"))


def read_csv(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


class Run:
    """One universe and its replay."""

    def __init__(self, spec):
        self.U = Universe.load(p(spec["data"]))
        self.units = [r["unit_id"] for r in read_csv(os.path.join(p(spec["wl"]), "units.csv"))]
        base = p(spec["replay"])
        self.S = {(int(r["n_cal"]), r["method"]): r for r in read_csv(base + "_summary.csv")}
        self.raw = read_csv(base + "_raw.csv")
        with open(base + "_run.json", encoding="utf8") as f:
            self.run = json.load(f)
        self.cells = {}
        for r in self.raw:
            self.cells.setdefault((int(r["n_cal"]), r["method"]), []).append(r)
        for k in self.cells:
            self.cells[k].sort(key=lambda r: int(r["rep"]))

    def col(self, n, m, c):
        return np.array([float(r[c]) for r in self.cells[(n, m)]])

    def cell(self, n, m):
        """violations, runs, Wilson interval, violation rate, mean cost / B1, fallback rate."""
        v = self.col(n, m, "violated")
        k, runs = int(v.sum()), len(v)
        lo, hi = wilson(k, runs)
        return dict(k=k, runs=runs, rate=k / runs, lo=lo, hi=hi, cost=float(self.col(n, m, "cost_ratio").mean()),
                    fb=float(self.col(n, m, "fallback").mean()))

    def aucs(self):
        return [auc(q.scores[:, 0].astype(float), q.oracle) for q in self.U.predicates]


def diff(a, b, n, m=PC):
    """Paired mean cost difference a - b over repetitions, with its bootstrap interval."""
    return paired_bootstrap(a.col(n, m, "cost_ratio"), b.col(n, m, "cost_ratio"), B=B, seed=SEED)


def same_universe(a, b):
    return (a.U.N == b.U.N and a.units == b.units
            and all(np.array_equal(x.oracle, y.oracle) for x, y in zip(a.U.predicates, b.U.predicates)))


def fmt_diff(d):
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"


def analyze(arm, a, H, say):
    """H12 for one arm. Returns a dict for the summary."""
    assert same_universe(a, H), (f"{arm}: its units differ from Haiku's; replay Haiku on the arm's units first "
                                 f"(amendment rule)")
    notes = a.U.meta.get("notes", {})
    out = dict(arm=arm, notes=notes, dropped=len(notes.get("dropped_units_without_score") or []))
    out["auc"], out["auc_h"] = a.aucs(), H.aucs()
    out["mean"], out["mean_h"] = float(np.mean(out["auc"])), float(np.mean(out["auc_h"]))
    out["threshold"] = out["mean_h"] - GAP
    out["weaker"] = out["mean"] <= out["threshold"] + 1e-12
    say("")
    say(f"== arm {arm}: {notes.get('proxy_model')} (reasoning effort {notes.get('reasoning_effort')}; API reports "
        f"{notes.get('model_reported')}), oracle {notes.get('oracle_model')} ==")
    say(f"N {a.U.N}; dropped units {out['dropped']}; units and Opus labels identical to tab:w2: True")
    for q, x, y in zip(a.U.predicates, out["auc"], out["auc_h"]):
        say(f"{q.name}: AUC against Opus {x:.4f} (Haiku {y:.4f})")
    say(f"mean AUC {out['mean']:.4f} (Haiku {out['mean_h']:.4f}); weaker iff <= {out['threshold']:.4f}: "
        f"{'weaker' if out['weaker'] else 'NOT weaker'}")
    diag = []
    for q, h in zip(a.U.predicates, H.U.predicates):
        for name, s, o in (("arm", q.scores[:, 0].astype(float), q.oracle),
                           ("Haiku", h.scores[:, 0].astype(float), h.oracle)):
            hi, top, low = s >= 0.95 - TOL, s >= 0.8 - TOL, s < 0.2 - TOL
            mid = ~top & ~low
            d = dict(pred=q.name, who=name, s95=float(hi.mean()), pos80=float(o[top].mean()) if top.any() else None,
                     n80=float(top.mean()), pos20=float(o[low].mean()) if low.any() else None,
                     n20=float(low.mean()), mid=float(mid.mean()), distinct=int(len(np.unique(s))))
            diag.append(d)
            say(f"{q.name} ({name}): share of scores >= 0.95 {d['s95']:.3f}; >= 0.8 {d['n80']:.3f} (Opus yes among "
                f"them {d['pos80'] if d['pos80'] is None else round(d['pos80'], 3)}); < 0.2 {d['n20']:.3f} (Opus yes "
                f"among them {d['pos20'] if d['pos20'] is None else round(d['pos20'], 3)}); between {d['mid']:.3f}; "
                f"{d['distinct']} distinct values")
    out["diag"] = diag
    cross = []                          # exploratory: where the arm and Haiku disagree sharply
    for q, h in zip(a.U.predicates, H.U.predicates):
        s, hs, o = q.scores[:, 0].astype(float), h.scores[:, 0].astype(float), q.oracle
        neg, pos = ~o & (hs <= 0.2 + TOL), o & (hs >= 0.8 - TOL)
        cross.append((q.name, int((neg & (s >= 0.8 - TOL)).sum()), int(neg.sum()),
                      int((pos & (s <= 0.2 + TOL)).sum()), int(pos.sum())))
        say(f"exploratory, {q.name}: of {neg.sum()} units with Opus no and Haiku <= 0.2, the arm scores "
            f"{cross[-1][1]} at >= 0.8; of {pos.sum()} with Opus yes and Haiku >= 0.8, it scores {cross[-1][3]} at "
            f"<= 0.2")
    out["cross"] = cross
    misses = []
    for n in NS:
        viol = a.col(n, PC, "violated") == 1
        short = TAU - np.minimum(a.col(n, PC, "recall"), a.col(n, PC, "precision"))[viol]
        misses.append((n, int(viol.sum()), len(viol), float(short.max()) if viol.any() else None))
    out["misses"] = misses
    out["stage"], out["stage_h"] = a.U.predicates[0].stage_costs[0], H.U.predicates[0].stage_costs[0]
    out["hind"], out["hind_h"] = a.run["hindsight_exec_cost_ratio"], H.run["hindsight_exec_cost_ratio"]
    say(f"stage cost {out['stage']:.6f} (Haiku {out['stage_h']:.6f}); $ per call {notes.get('mean_cost_per_call_usd')}; "
        f"mean tokens {notes.get('mean_tokens_per_call')}")
    say(f"hindsight-best execution cost / B1: {out['hind']:.3f} (Haiku {out['hind_h']:.3f}); grid {a.run['grid_size']} "
        f"plans")
    say("")
    say("violation [Wilson] / cost / fallback (Haiku, tab:w2, in brackets); paired cost difference arm - Haiku")
    cells = []
    for n in NS:
        for m in METHODS:
            c, h = a.cell(n, m), H.cell(n, m)
            d = diff(a, H, n, m)
            viol = a.col(n, m, "violated") == 1
            short = TAU - np.minimum(a.col(n, m, "recall"), a.col(n, m, "precision"))[viol]
            miss = f"; misses median {np.median(short):.4f} max {short.max():.4f}" if viol.any() else ""
            say(f"  n={n} {m}: {c['rate']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] / {c['cost']:.3f} / {c['fb']:.2f}  "
                f"(Haiku {h['rate']:.3f} / {h['cost']:.3f} / {h['fb']:.2f}); diff {fmt_diff(d)}{miss}")
            cells.append((m, n, c, h, d))
    out["cells"] = cells
    say("")
    say("PlanCert K=8 against B1 (cost / B1 with its bootstrap interval)")
    vs_b1 = []
    for n in NS:                       # B1's cost ratio is 1 in every repetition, so the interval is 1 + the difference's
        _, lo, hi = paired_bootstrap(a.col(n, PC, "cost_ratio"), a.col(n, "B1 oracle", "cost_ratio"), B=B, seed=SEED)
        c = a.cell(n, PC)
        vs_b1.append((n, c["cost"], 1 + lo, 1 + hi, c["fb"]))
        say(f"  n={n}: {c['cost']:.3f} [{1 + lo:.3f}, {1 + hi:.3f}] of B1; fallback {c['fb']:.2f}")
    out["vs_b1"] = vs_b1
    say("PlanCert K=8 minus the baselines on the same repetitions")
    vs_base = []
    for n in NS:
        for m in ["B2 fixed", "B4 even split", "B6 posterior", "B7 grid LTT"]:
            d = paired_bootstrap(a.col(n, PC, "cost_ratio"), a.col(n, m, "cost_ratio"), B=B, seed=SEED)
            vs_base.append((n, m, d))
            say(f"  n={n}: PlanCert K=8 - {m}: {fmt_diff(d)}")
    out["vs_base"] = vs_base
    # ---- H12
    rates = [a.cell(n, PC)["rate"] for n in NS]
    out["a_rates"], out["a"] = rates, all(r <= BOUND + 1e-12 for r in rates)
    rec, prec = set(), set()
    for n in NS:
        rec.update(a.col(n, "B2 fixed", "recall").round(12)); prec.update(a.col(n, "B2 fixed", "precision").round(12))
    assert len(rec) == 1 and len(prec) == 1, "B2 uses no labels: one plan in every repetition"
    out["b2"] = (float(rec.pop()), float(prec.pop()))
    out["b"] = out["b2"][0] < TAU or out["b2"][1] < TAU
    out["c_diffs"] = [diff(a, H, n) for n in NS]
    out["c"] = all(d[1] > 0 for d in out["c_diffs"])
    say("")
    say(f"H12 ({arm}) informativeness: mean AUC {out['mean']:.4f} {'<=' if out['weaker'] else '>'} "
        f"{out['threshold']:.4f} -> {'weaker proxy' if out['weaker'] else 'NOT weaker: H12 is not informative'}")
    say(f"H12 ({arm}) (a) PlanCert K=8 violation <= {BOUND} at every n: "
        f"{', '.join(f'{r:.4f}' for r in rates)} -> {'PASS' if out['a'] else 'FAIL'}")
    say(f"H12 ({arm}) (b) B2 violates: recall {out['b2'][0]:.4f}, precision {out['b2'][1]:.4f} -> "
        f"{'PASS' if out['b'] else 'FAIL'}")
    say(f"H12 ({arm}) (c) PlanCert K=8 costs more than with Haiku at every n: "
        f"{'; '.join(f'n={n} {fmt_diff(d)}' for n, d in zip(NS, out['c_diffs']))} -> {'PASS' if out['c'] else 'FAIL'}")
    out["verdict"] = verdict_text(out)
    say(f"H12 ({arm}): {out['verdict']}")
    return out


def verdict_text(r):
    parts = f"(a) {'holds' if r['a'] else 'fails'}, (b) {'holds' if r['b'] else 'fails'}, (c) {'holds' if r['c'] else 'fails'}"
    return parts if r["weaker"] else f"not informative (not a weaker proxy; for reference: {parts})"


# ---------------------------------------------------------------- run records (no conversation text)
def records(say):
    """Calls, dollars and batch times of both arms, from the raw API results in data/ (private). They are saved to
    run_record.json, which is read instead where data/ is absent (a clean clone)."""
    import run_w2_nano_proxy as runner
    saved = os.path.join(HERE, "run_record.json")
    if all(os.path.exists(runner.p_results(arm)) for arm in ARMS):
        out = {}
        for arm in ARMS:
            res = runner.rows(arm)
            passed = [r for r in res if r["batch_id"] not in runner.NOT_PASS]
            ok = [r for r in passed if r.get("value") is not None]
            d = dict(smoke=len([r for r in res if r["batch_id"] == "smoke" and r.get("usage")]),
                     scored=len({r["custom_id"] for r in ok}), failed=len(passed) - len(ok),
                     direct=len([r for r in passed if str(r["batch_id"]).startswith("direct")]),
                     spent=runner.spent(arm), spent_c=runner.spent(arm, True),
                     models=sorted({r["model"] for r in res if r.get("model")}))
            d["batches"] = [dict(batch_id=b["batch_id"], requests=len(b["custom_ids"]), created=b["created"],
                                 collected_at=b.get("collected_at"), final_status=b.get("final_status", "open"))
                            for b in runner.w2.jl_read(runner.p_batches(arm))]
            path = os.path.join(runner.run_dir(arm), "amendment_commit.txt")
            d["commit"] = "(not recorded)"
            if os.path.exists(path):
                with open(path, encoding="utf8") as f:
                    d["commit"] = f.read().strip()
            d["errors"] = {}
            for r in passed:
                if r.get("value") is None:
                    d["errors"][str(r.get("error"))] = d["errors"].get(str(r.get("error")), 0) + 1
            out[arm] = d
        with open(saved, "w", encoding="utf8") as f:
            json.dump(out, f, indent=1)
    elif os.path.exists(saved):
        with open(saved, encoding="utf8") as f:
            out = json.load(f)
    else:
        say("run record: not available (no data/ run folders and no run_record.json)")
        return {}
    for arm, d in out.items():
        say(f"{arm}: smoke calls {d['smoke']}; pass requests scored {d['scored']}, failed attempts {d['failed']} "
            f"{d['errors'] or ''}, direct retries {d['direct']}; ${d['spent']:.4f} billed (conservative "
            f"${d['spent_c']:.4f}); batches " + ", ".join(
                f"{b['batch_id']} ({b['requests']} req, created {b['created']}, collected "
                f"{b['collected_at'] or '-'}, {b['final_status']})" for b in d["batches"]))
    say(f"study spend (both arms, smoke included): ${sum(v['spent'] for v in out.values()):.4f} billed, "
        f"${sum(v['spent_c'] for v in out.values()):.4f} conservative; cap ${runner.BUDGET_USD:.2f}")
    return out


# ---------------------------------------------------------------- SUMMARY.md
def summary_md(res, H, luna, rec, path):
    L = []
    w = L.append
    w("# W2 with `gpt-5-nano` as the proxy, two arms (H12)")
    w("")
    w("Amendment `amendments/2026-11-29_weak_proxy.md`; oracle Claude Opus run 1 (unchanged); W2, 4,176 units, both "
      "predicates; fine grid, n = 400 / 800 / 1600, R = 400, seed 20261105. Scores: `scores.txt` "
      "(`python -I results/nano_proxy/score.py`).")
    w("")
    w("## In short")
    w("")
    for r in res:
        below = [str(n) for n, _, _, hi, _ in r["vs_b1"] if hi < 1]
        w(f"- **{r['arm']}** (mean AUC {r['mean']:.3f} against Haiku's {r['mean_h']:.3f}, "
          f"{'weaker' if r['weaker'] else 'not weaker'}): H12 {r['verdict']}. PlanCert K = 8 costs "
          f"{' / '.join(f'{c:.3f}' for _, c, _, _, _ in r['vs_b1'])} of B1 at n = 400 / 800 / 1600; its interval lies "
          f"below B1 {'at n = ' + ', '.join(below) + ' only' if below else 'at no n'}.")
    w("")
    w("## Verdicts")
    w("")
    w("\"holds\" and \"fails\" refer to the hypothesis part.")
    w("")
    w("| arm | AUC personal_attack / content_dispute | mean (weaker if <= "
      f"{res[0]['threshold']:.4f}) | weaker? | (a) PlanCert K=8 violates at most 0.130 (rates at n=400/800/1600) | "
      "(b) B2 violates (its recall / precision) | (c) PlanCert K=8 costs more than with Haiku (difference at "
      "n=400/800/1600 [95% CI]) | H12 |")
    w("|---|---|---|---|---|---|---|---|")
    for r in res:
        w(f"| {r['arm']} | {r['auc'][0]:.4f} / {r['auc'][1]:.4f} (Haiku {r['auc_h'][0]:.4f} / {r['auc_h'][1]:.4f}) | "
          f"{r['mean']:.4f} | {'yes' if r['weaker'] else 'no'} | "
          f"{' / '.join(f'{x:.3f}' for x in r['a_rates'])}: {'holds' if r['a'] else 'fails'} | "
          f"{r['b2'][0]:.3f} / {r['b2'][1]:.3f}: {'holds' if r['b'] else 'fails'} | "
          f"{' / '.join(fmt_diff(d) for d in r['c_diffs'])}: {'holds' if r['c'] else 'fails'} | {r['verdict']} |")
    w("")
    w("## PlanCert K = 8 against B1 (total cost as a share of B1)")
    w("")
    w("| arm | n = 400 | n = 800 | n = 1600 |")
    w("|---|---|---|---|")
    for r in res:
        w(f"| {r['arm']} | " + " | ".join(f"{c:.3f} [{lo:.3f}, {hi:.3f}], fallback {fb:.2f}"
                                          for _, c, lo, hi, fb in r["vs_b1"]) + " |")
    for lab, x in (("Haiku", H), ("gpt-6-luna (H11)", luna)):
        if x is not None:
            w(f"| {lab} | " + " | ".join(f"{x.cell(n, PC)['cost']:.3f}, fallback {x.cell(n, PC)['fb']:.2f}"
                                       for n in NS) + " |")
    for r in res:
        w("")
        w(f"## Arm {r['arm']}: violation, cost and fallback")
        w("")
        w("| method | n | violation [Wilson] | cost / B1 | fallback | Haiku: violation / cost / fallback | cost "
          "minus Haiku [95% CI] |")
        w("|---|---|---|---|---|---|---|")
        for m, n, c, h, d in r["cells"]:
            w(f"| {m} | {n} | {c['rate']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | {c['cost']:.3f} | {c['fb']:.2f} | "
              f"{h['rate']:.3f} / {h['cost']:.3f} / {h['fb']:.2f} | {fmt_diff(d)} |")
        w("")
        w("PlanCert K = 8 misses: " + "; ".join(
            f"{k} of {runs} at n = {n}" + (f" (short by at most {short:.4f})" if k else "")
            for n, k, runs, short in r["misses"]) + ".")
        w("")
        w("PlanCert K = 8 minus each baseline, same repetitions: " + "; ".join(
            f"n={n} {m} {fmt_diff(d)}" for n, m, d in r["vs_base"]) + ".")
    w("")
    w("## Proxy diagnostics")
    w("")
    w("| arm | predicate | who | share >= 0.95 | share >= 0.8 (Opus yes among them) | share < 0.2 (Opus yes among "
      "them) | share in between | distinct values |")
    w("|---|---|---|---|---|---|---|---|")
    for r in res:
        for d in r["diag"]:
            pos = lambda x: "-" if x is None else f"{x:.3f}"
            w(f"| {r['arm']} | {d['pred']} | {d['who']} | {d['s95']:.3f} | {d['n80']:.3f} ({pos(d['pos80'])}) | "
              f"{d['n20']:.3f} ({pos(d['pos20'])}) | {d['mid']:.3f} | {d['distinct']} |")
    w("")
    w("Exploratory (not part of H12), where the arm and Haiku disagree sharply:")
    for r in res:
        w(f"- {r['arm']}: " + "; ".join(
            f"{p_}: scores >= 0.8 on {a_} of {n_} units with Opus no and Haiku <= 0.2, and <= 0.2 on {b_} of {m_} with "
            f"Opus yes and Haiku >= 0.8" for p_, a_, n_, b_, m_ in r["cross"]) + ".")
    w("")
    w("| arm | mean tokens in / out (reasoning) | $ per call (Batch) | stage cost (Haiku "
      f"{res[0]['stage_h']:.4f}) | hindsight-best execution / B1 (Haiku {res[0]['hind_h']:.3f}) | model reported |")
    w("|---|---|---|---|---|---|")
    for r in res:
        n = r["notes"]
        t = n.get("mean_tokens_per_call") or {}
        w(f"| {r['arm']} | {t.get('input_tokens', 0):.0f} / {t.get('output_tokens', 0):.1f} "
          f"({t.get('reasoning_tokens', 0):.1f}) | ${n['mean_cost_per_call_usd'][n['proxy_model']]:.7f} | "
          f"{r['stage']:.4f} | {r['hind']:.3f} | {', '.join(n.get('model_reported') or [])} |")
    if len(res) == 2 and luna is not None:
        w("")
        w("## Context (exploratory, not part of H12)")
        w("")
        w(f"- gpt-6-luna (H11): mean AUC {np.mean(luna.aucs()):.4f}; PlanCert K=8 violations "
          f"{' / '.join(format(luna.cell(n, PC)['rate'], '.3f') for n in NS)}.")
        a, b = res[0]["_run"], res[1]["_run"]
        w("- PlanCert K=8 cost, minimal minus low: " + "; ".join(
            f"n={n} {fmt_diff(diff(b, a, n))}" for n in NS) + ".")
    if rec:
        w("")
        w("## Spend and run record")
        w("")
        total = sum(v["spent"] for v in rec.values())
        w(f"- Study spend, both arms, smoke test included: **${total:.4f}** (budget guard's conservative figure "
          f"${sum(v['spent_c'] for v in rec.values()):.4f}); cap $5.")
        for arm, v in rec.items():
            w(f"- {arm}: {v['smoke']} smoke calls; {v['scored']} of 8,352 requests scored; {v['failed']} failed "
              f"attempts{' ' + str(v['errors']) if v['errors'] else ''}; {v['direct']} direct retries; "
              f"${v['spent']:.4f}; model {', '.join(v['models'])}. Batches: " + ", ".join(
                  f"{b['batch_id']} ({b['requests']} requests, created {b['created']}, {b['final_status']})"
                  for b in v["batches"]) + ".")
        w("- Amendment commit recorded before the first call: "
          + next(iter(rec.values()))["commit"].replace("\n", "; ") + ".")
    notes = os.path.join(HERE, "notes.md")
    if os.path.exists(notes):
        w("")
        with open(notes, encoding="utf8") as f:
            w(f.read().rstrip())
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")


def main():
    lines = []

    def say(s):
        lines.append(s)

    H = Run(HAIKU)
    luna = Run(LUNA) if os.path.exists(p(LUNA["data"])) else None
    say("H12 (amendments/2026-11-29_weak_proxy.md): W2 with gpt-5-nano as the proxy, two arms")
    check = os.path.join(HERE, "pairing_check.txt")
    if os.path.exists(check):
        with open(check, encoding="utf8") as f:
            say(f.read().split("seconds:")[0].strip())
    res = []
    for arm, spec in ARMS.items():
        if not os.path.exists(p(spec["replay"]) + "_raw.csv"):
            say(f"== arm {arm}: no replay (not run) ==")
            continue
        a = Run(spec)
        r = analyze(arm, a, H, say)
        r["_run"] = a
        res.append(r)
    say("")
    say("== run record ==")
    rec = records(say)
    if len(res) == 2:
        say("")
        say("exploratory: PlanCert K=8 cost, minimal - low: " + "; ".join(
            f"n={n} {fmt_diff(diff(res[1]['_run'], res[0]['_run'], n))}" for n in NS))
    with open(os.path.join(HERE, "scores.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    if res:
        summary_md(res, H, luna, rec, os.path.join(HERE, "SUMMARY.md"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

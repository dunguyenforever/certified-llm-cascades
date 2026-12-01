"""Write workloads/usage.json: calls, tokens, dollars and batch times of every model pass behind the paper.

    python -I scripts/make_usage.py [--data DIR]      # DIR holds the private call records (default: data/)

The call records in data/W2_run/, W4_run/, W5_run/, W2_nano_low_run/, W2_nano_min_run/ and W6_run/ are git-ignored:
they hold key labels and batch IDs and sit next to third-party text. This script keeps only what backs the paper's
cost figures and the timing of the dated amendments: per pass, the model requested and the models the API reported,
calls answered, failed attempts (resent until answered), direct retries, tokens, dollars (from the runners' own price
tables and cost functions), and the first and last batch creation times; per pilot and smoke test the same in short;
per amendment its SHA-256 and when it was sealed, committed and checked. No key label, batch ID, request or text is
written, and no replay or table reads usage.json. Times are local (UTC-5) unless they carry an offset.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import run_w2_nano_proxy  # noqa: E402,F401  (its import adds the gpt-5-nano and gpt-6-luna prices to run_w2_openai)
import run_w2_openai as h9  # noqa: E402
import run_w2_wiki as w2  # noqa: E402


def jl(path):
    return w2.jl_read(path)


def is_direct(r):
    return str(r.get("batch_id", "")).startswith("direct") or bool(r.get("direct")) or r.get("batch") is False


def claude_usd(r):
    return w2.cost(r["model"], r["usage"], batch=not is_direct(r)) if r.get("usage") else 0.0


def openai_usd(r):
    return h9.cost(r["usage"], batch=r.get("batch", True), model=r.get("model")) if r.get("usage") else 0.0


def tally(rows, usd):
    """Calls answered (distinct requests with a value), failed attempts, direct retries, tokens and dollars."""
    out = dict(calls_answered=len({r["custom_id"] for r in rows if r.get("value") is not None}),
               failed_attempts=sum(r.get("value") is None for r in rows),
               direct_calls=sum(is_direct(r) for r in rows),
               models_returned=sorted({r["model"] for r in rows if r.get("model")}),
               input_tokens=sum((r.get("usage") or {}).get("input_tokens", 0) for r in rows),
               output_tokens=sum((r.get("usage") or {}).get("output_tokens", 0) for r in rows))
    cached = sum((r.get("usage") or {}).get("cached_tokens", 0) or 0 for r in rows)
    if cached:
        out["cached_input_tokens"] = cached
    out["usd"] = round(sum(usd(r) for r in rows), 4)
    return out


def times(batches):
    created = sorted(b["created"] for b in batches)
    out = dict(batches=len(batches), first_batch_created=created[0], last_batch_created=created[-1]) if created else {}
    failed = sum(b.get("final_status") == "failed" for b in batches)
    if failed:
        out["batches_failed_and_resent"] = failed
    return out


def amendment(run, first_call=None):
    """SHA-256 and seal time from amendment.sha256; commit and check times from amendment_commit.txt, if any."""
    sha, f, _, sealed = open(os.path.join(run, "amendment.sha256"), encoding="utf8").read().split()[:4]
    out = dict(file=f, sha256=sha, sealed=sealed)
    p = os.path.join(run, "amendment_commit.txt")
    if os.path.exists(p):
        words = open(p, encoding="utf8").read().split()
        stamps = [w for w in words if w[:4] == "2026" and "T" in w]   # commit time, then the runner's check
        out.update(committed=stamps[0], checked_before_pass=stamps[-1])   # W6: after its pilot, before the pass
    if first_call:
        out["first_call"] = first_call
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "workloads", "usage.json"))
    a = ap.parse_args()
    D = lambda *p: os.path.join(a.data, *p)  # noqa: E731
    passes, pilots, other = [], [], []

    # W2 (Claude): oracle run 1, oracle run 2 (H8), Haiku proxy, Sonnet middle stage (H7). The 300-conversation pilot
    # is part of run 1 and the proxy pass (its units were not asked again); it ran before commit 723f7b3.
    rows = jl(D("W2_run", "results.jsonl"))
    batches = jl(D("W2_run", "batches.jsonl"))
    names = {"oracle": ("W2", "H1-H4", "oracle, run 1"), "oracle2": ("W2", "H8", "oracle, run 2"),
             "proxy": ("W2", "H1-H4", "proxy"), "middle": ("W2", "H7", "middle stage")}
    for role, (wl, hyp, what) in names.items():
        sel = [r for r in rows if r["role"] == role]
        entry = dict(workload=wl, hypotheses=hyp, stage=what, model_requested=w2.MODELS[role],
                     api="Anthropic Message Batches", **tally(sel, claude_usd), **times([b for b in batches if b["role"] == role]))
        if role == "middle":
            ok = [r for r in sel if r.get("value") is not None and not is_direct(r)]
            entry["usd_answered_in_batches"] = round(sum(claude_usd(r) for r in ok), 4)
        passes.append(entry)
    pilot_units = {r["unit_id"] for r in csv.DictReader(open(os.path.join(ROOT, "workloads", "W2", "pilot", "units.csv"),
                                                                 encoding="utf8"))}
    sel = [r for r in rows if r["role"] in ("oracle", "proxy") and r["unit_id"] in pilot_units]
    pb = [b for b in batches if b["created"] < "2026-11-24T17:19:01"]
    pilots.append(dict(workload="W2", what=f"pilot on {len(pilot_units)} conversations, before commit 723f7b3",
                       models=sorted({r["model"] for r in sel}), **tally(sel, claude_usd), **times(pb)))

    # H9: gpt-6.2-sol as a second oracle family on W2; its cost pilot is listed under other calls
    rows = jl(D("W2_run", "openai_results.jsonl"))
    sel = [r for r in rows if r["batch_id"] not in h9.NOT_PASS]
    passes.append(dict(workload="W2", hypotheses="H9", stage="oracle, second family", model_requested=h9.MODEL,
                       api="OpenAI Batch API, Chat Completions", **tally(sel, openai_usd),
                       **times(jl(D("W2_run", "openai_batches.jsonl")))))
    cp = [r for r in rows if r["batch_id"] == "costpilot"]
    other.append(dict(workload="W2", what="H9 cost pilot (direct calls)", models=sorted({r["model"] for r in cp}),
                      calls=len(cp), usd=round(sum(openai_usd(r) for r in cp), 4)))

    # H11: gpt-6-luna as a second-family proxy on W2; smoke calls under other calls
    rows = jl(D("W2_run", "openai_proxy_results.jsonl"))
    sel = [r for r in rows if r["batch_id"] != "smoke"]
    passes.append(dict(workload="W2", hypotheses="H11", stage="proxy, second family", model_requested="gpt-6-luna",
                       api="OpenAI Batch API, Chat Completions", **tally(sel, openai_usd),
                       **times(jl(D("W2_run", "openai_proxy_batches.jsonl")))))
    sm = [r for r in rows if r["batch_id"] == "smoke"]
    other.append(dict(workload="W2", what="H11 smoke test (direct calls)", models=sorted({r["model"] for r in sm}),
                      calls=len(sm), usd=round(sum(openai_usd(r) for r in sm), 4)))

    # H12: gpt-5-nano as a weaker proxy on W2, at low and at minimal reasoning effort
    amend = []
    for arm, run in (("low", "W2_nano_low_run"), ("minimal", "W2_nano_min_run")):
        rows = jl(D(run, "openai_proxy_results.jsonl"))
        bl = jl(D(run, "openai_proxy_batches.jsonl"))
        sel = [r for r in rows if r["batch_id"] != "smoke"]
        passes.append(dict(workload="W2", hypotheses="H12", stage=f"proxy, reasoning effort {arm}",
                           model_requested="gpt-5-nano", api="OpenAI Batch API, Chat Completions",
                           **tally(sel, openai_usd), **times(bl)))
        sm = [r for r in rows if r["batch_id"] == "smoke"]
        if sm:
            other.append(dict(workload="W2", what=f"H12 smoke test, effort {arm} (direct calls)",
                              models=sorted({r["model"] for r in sm}), calls=len(sm),
                              usd=round(sum(openai_usd(r) for r in sm), 4)))
        if arm == "low":
            amend.append(dict(hypotheses="H12", **amendment(D(run))))

    # W4: Opus on 90,000 pairs; the 1,000-pair pilot ran before commit 0823004. Failed attempts are requests refused
    # for lack of credit on one account and resent on another.
    rows = jl(D("W4_run", "results.jsonl"))
    bl = jl(D("W4_run", "batches.jsonl"))
    passes.append(dict(workload="W4", hypotheses="H1, H2, H6", stage="oracle", model_requested="claude-opus-5-5",
                       api="Anthropic Message Batches", **tally(rows, claude_usd), **times(bl)))
    pb = [b for b in bl if b["created"] < "2026-11-25T22:17:07"]
    ids = {c for b in pb for c in b["custom_ids"]}
    sel = [r for r in rows if r["custom_id"] in ids]
    pilots.append(dict(workload="W4", what=f"pilot on {len(ids)} pairs, before commit 0823004",
                       models=sorted({r["model"] for r in sel if r.get("model")}), **tally(sel, claude_usd), **times(pb)))

    # W5: Opus and Haiku on the filter's 300 left reviews; smoke calls under other calls
    rows = jl(D("W5_run", "results.jsonl"))
    bl = jl(D("W5_run", "batches.jsonl"))
    for role in ("oracle", "proxy"):
        sel = [r for r in rows if r["role"] == role]
        passes.append(dict(workload="W5", hypotheses="H10", stage=role, model_requested=sel[0]["model"],
                           api="Anthropic Message Batches", **tally(sel, claude_usd), **times(bl)))
    sm = jl(D("W5_run", "smoke.jsonl"))
    other.append(dict(workload="W5", what="smoke test (direct calls)", models=sorted({r["model"] for r in sm}),
                      calls=len(sm), usd=round(sum(w2.cost(r["model"], r["usage"], batch=False)
                                                    for r in sm if r.get("usage")), 4)))
    amend.insert(0, dict(hypotheses="H10", **amendment(D("W5_run"), first_call=min(r["created"] for r in sm))))

    # W6: Opus and Haiku on 90,000 pairs; the 1,000-pair pilot ran before the amendment was committed
    rows = jl(D("W6_run", "results.jsonl"))
    bl = jl(D("W6_run", "batches.jsonl"))
    for role in ("oracle", "proxy"):
        sel = [r for r in rows if r["role"] == role]
        passes.append(dict(workload="W6", hypotheses="H13", stage=role, model_requested=sel[0]["model"],
                           api="Anthropic Message Batches", **tally(sel, claude_usd),
                           **times([b for b in bl if role in b["roles"]])))
    pilot = {r["unit_id"] for r in csv.DictReader(open(D("W6_run", "pilot.csv"), encoding="utf8"))}
    sel = [r for r in rows if r["unit_id"] in pilot]
    pb = [b for b in bl if b["created"] < "2026-11-29T10:56:34-0500"]
    pilots.append(dict(workload="W6", what=f"pilot on {len(pilot)} pairs, before the amendment's commit",
                       models=sorted({r["model"] for r in sel}), **tally(sel, claude_usd), **times(pb)))
    sm = jl(D("W6_run", "smoke.jsonl"))
    other.append(dict(workload="W6", what="smoke test (direct calls)", models=sorted({r["model"] for r in sm}),
                      calls=len(sm), usd=round(sum(w2.cost(r["model"], r["usage"], batch=False)
                                                    for r in sm if r.get("usage")), 4)))
    amend.append(dict(hypotheses="H13", **amendment(D("W6_run"))))

    doc = dict(about="Calls, tokens, dollars and batch times of every model pass behind the paper, written by "
                     "scripts/make_usage.py from the private call records. Dollars use the runners' price tables "
                     "(standard rates, batches at half) and include failed attempts and direct retries. A pilot's "
                     "calls are part of its pass (pilot units were not asked again), except where noted.",
               passes=passes, pilots=pilots, other_calls=other, amendments=amend,
               total_usd=round(sum(p["usd"] for p in passes) + sum(o["usd"] for o in other), 2))
    with open(a.out, "w", encoding="utf8", newline="\n") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for p in passes:
        print(f"{p['workload']} {p['hypotheses']:<10} {p['stage']:<28} {p['calls_answered']:>7} calls  ${p['usd']:.2f}")
    for p in pilots:
        print(f"{p['workload']} pilot: {p['calls_answered']} calls, ${p['usd']:.2f}")
    print(f"wrote {os.path.relpath(a.out, ROOT).replace(os.sep, '/')}; total ${doc['total_usd']:.2f}")


if __name__ == "__main__":
    main()

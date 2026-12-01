"""W5 real-model runner: the filter `mentions_acting` on W4's 300 left reviews (Opus oracle, Haiku proxy), resumable.
W5 = this filter, then W4's join `same_movie_same_verdict`, over W4's 90,000 pairs (amendments/2026-11-27_W5.md).

    python scripts/run_w5_filter.py smoke     # 5 direct calls per model; prints the projection for the full pass
    python scripts/run_w5_filter.py submit    # one batch: 300 Opus + 300 Haiku requests (refused above the $5 cap)
    python scripts/run_w5_filter.py collect   # download finished batches (run again until done)
    python scripts/run_w5_filter.py run       # submit + poll + collect until every review has both answers
    python scripts/run_w5_filter.py retry     # direct calls (up to 16,000 output tokens) for requests that failed twice
    python scripts/run_w5_filter.py status    # progress and dollars (no answers are printed)
    python scripts/run_w5_filter.py export    # workloads/W5/all: IDs, labels and scores only

Texts stay in data/ (git-ignored): the records are read from data/W4_run/records.jsonl and the outputs are logged in
data/W5_run/. Keys come from api_keys.txt through plancert.keypool. Nothing here prints a review text or a key.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from run_w2_wiki import SCHEMAS, cost, jl_append, jl_read, parse, usage_dict  # noqa: E402
from run_w4_reviews import (is_credit_error, make_pool, preflight, read_csv, record_block, records,  # noqa: E402
                            write_csv)

WL = os.path.join(ROOT, "workloads", "W5")
W4 = os.path.join(ROOT, "workloads", "W4", "all")
RUN = os.environ.get("W5_RUN", os.path.join(ROOT, "data", "W5_run"))
AMEND = os.path.join(ROOT, "amendments", "2026-11-27_W5.md")
PROMPTS = json.load(open(os.path.join(WL, "prompts.json"), encoding="utf8"))
PRED = PROMPTS["predicates"][0]
MODELS = {"oracle": PROMPTS["oracle_model"], "proxy": PROMPTS["proxy_model"]}
UNIT_USD = PROMPTS["cost_unit_usd"]
CAP_USD = 5.0
NL = 300
P_SMOKE, P_RESULTS, P_BATCHES, P_SHA = (os.path.join(RUN, f) for f in
                                         ("smoke.jsonl", "results.jsonl", "batches.jsonl", "amendment.sha256"))


def rid(i):
    return f"L{i:03d}"


def cid(role, i):
    return f"{role[0]}-{i}"          # o-17 / p-17


def split_cid(c):
    h, i = c.split("-")
    return {"o": "oracle", "p": "proxy"}[h], int(i)


def seal_amendment():
    """Record the amendment's SHA-256 before the first call; refuse to call if it changed since."""
    os.makedirs(RUN, exist_ok=True)
    h = hashlib.sha256(open(AMEND, "rb").read()).hexdigest()
    if os.path.exists(P_SHA):
        old = open(P_SHA, encoding="utf8").read().split()[0]
        if old != h:
            raise SystemExit(f"{AMEND} changed after the first call (sealed {old}, now {h}); restore it")
    else:
        with open(P_SHA, "w", encoding="utf8") as f:
            f.write(f"{h}  amendments/2026-11-27_W5.md  sealed {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    print(f"amendment sha256 {h}")


def request_params(role, rec, max_tokens=None):
    kind = role
    instr = PROMPTS["oracle_instruction" if kind == "oracle" else "proxy_instruction"]
    user = f"{record_block('a', rec)}\n\nQuestion: {PRED['question']}\n\n{instr}"
    return dict(model=MODELS[role], max_tokens=max_tokens or (4000 if kind == "oracle" else 2000),
                system=PROMPTS["system"], messages=[{"role": "user", "content": user}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMAS[kind]}})


def all_cids():
    return [cid(r, i) for r in ("oracle", "proxy") for i in range(NL)]


# ---------------------------------------------------------------- money
def per_call_usd(rows):
    out = {}
    for role in ("oracle", "proxy"):
        cs = [cost(r["model"], r["usage"]) for r in rows if r["role"] == role and r.get("usage")]
        if cs:
            out[role] = sum(cs) / len(cs)
    return out


def spent_usd():
    s = sum(cost(r["model"], r["usage"], batch=False) for r in jl_read(P_SMOKE) if r.get("usage"))
    s += sum(cost(r["model"], r["usage"], batch=not r.get("direct")) for r in jl_read(P_RESULTS) if r.get("usage"))
    return s


def projection():
    """Spent so far + every request without a result, at the measured mean Batch $ per call (smoke calls if the
    pass has none yet)."""
    res = jl_read(P_RESULTS)
    pc = per_call_usd([r for r in res if r.get("value") is not None]) or {}
    smoke = per_call_usd(jl_read(P_SMOKE))
    done = {r["custom_id"] for r in res if r.get("value") is not None}
    left = [c for c in all_cids() if c not in done]
    est = sum(pc.get(split_cid(c)[0], smoke.get(split_cid(c)[0], 0.0)) for c in left)
    return spent_usd(), est, smoke


# ---------------------------------------------------------------- commands
def cmd_smoke(a):
    seal_amendment()
    rec = records()["L"]
    pool = make_pool()
    rows = []
    for role in ("oracle", "proxy"):
        for i in range(5):
            msg = pool.call(lambda c: c.messages.create(**request_params(role, rec[i])))
            val, err = parse(role, msg)
            ud = usage_dict(msg.usage)
            rows.append(dict(role=role, review=rid(i), model=msg.model, usage=ud, ok=val is not None, error=err,
                             key=pool.label, created=time.strftime("%Y-%m-%dT%H:%M:%S")))
            print(f"[{pool.label}] {role} {rid(i)} model={msg.model} ok={val is not None} err={err} usage={ud} "
                  f"(batch ${cost(msg.model, ud):.5f})")
    jl_append(P_SMOKE, rows)     # answers are not stored: the smoke test is for parameters and tokens only
    spent, est, smoke = projection()
    print(f"mean Batch $ per call: Opus {smoke['oracle']:.6f}, Haiku {smoke['proxy']:.6f}; full pass "
          f"{NL} + {NL} calls about ${est:.3f}; spent so far ${spent:.4f}; projected total ${spent + est:.3f} "
          f"(cap ${CAP_USD:.2f})")
    if spent + est > CAP_USD:
        print("STOP: the projection exceeds the cap; nothing will be submitted")
        return 4
    return 0


def done_and_pending():
    done = {r["custom_id"] for r in jl_read(P_RESULTS) if r.get("value") is not None}
    pending, tries = set(), {}
    for b in jl_read(P_BATCHES):
        for c in b["custom_ids"]:
            tries[c] = tries.get(c, 0) + 1
        if not b.get("collected"):
            pending.update(b["custom_ids"])
    return done, pending, tries


def cmd_submit(a):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    seal_amendment()
    if not jl_read(P_SMOKE):
        raise SystemExit("run smoke first")
    spent, est, _ = projection()
    print(f"projected total ${spent + est:.3f} (spent ${spent:.4f})")
    if spent + est > CAP_USD:
        print("STOP: the projection exceeds the cap")
        return 4
    rec = records()["L"]
    done, pending, tries = done_and_pending()
    todo = [c for c in all_cids() if c not in done | pending and tries.get(c, 0) < 2]
    if not todo:
        print("nothing to submit")
        return 0
    pool = make_pool()
    preflight(pool)
    reqs = [Request(custom_id=c, params=MessageCreateParamsNonStreaming(**request_params(split_cid(c)[0],
                                                                                       rec[split_cid(c)[1]])))
            for c in todo]
    batch = pool.call(lambda cl: cl.messages.batches.create(requests=reqs))
    jl_append(P_BATCHES, [{"batch_id": batch.id, "key": pool.label, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           "custom_ids": todo, "collected": False}])
    print(f"submitted {len(todo)} requests as {batch.id} on key '{pool.label}'")
    return 0


def _row(c, msg, extra):
    role, i = split_cid(c)
    row = dict(custom_id=c, role=role, predicate=PRED["name"], unit_id=rid(i), value=None, **extra)
    val, err = parse(role, msg)
    if msg.model != MODELS[role]:
        val, err = None, f"model mismatch: {msg.model}"
    row.update(value=val, error=err, model=msg.model, usage=usage_dict(msg.usage), stop=msg.stop_reason)
    return row


def cmd_collect(a):
    pool = make_pool()
    batches = jl_read(P_BATCHES)
    have = {r.get("batch_id") for r in jl_read(P_RESULTS)}
    for b in batches:
        if b.get("collected") or b["batch_id"] in have:
            b["collected"] = True
            continue
        client = pool.client_for(b["key"])
        info = client.messages.batches.retrieve(b["batch_id"])
        if info.processing_status != "ended":
            rc = info.request_counts
            print(f"{b['batch_id']}: {info.processing_status} ({rc.succeeded} done, {rc.processing} running)")
            continue
        out, failed = [], {}
        for res in client.messages.batches.results(b["batch_id"]):
            extra = dict(batch_id=b["batch_id"], key=b["key"])
            if res.result.type == "succeeded":
                row = _row(res.custom_id, res.result.message, extra)
            else:
                role, i = split_cid(res.custom_id)
                err = res.result.type
                if err == "errored":
                    e = res.result.error
                    err = f"errored: {getattr(getattr(e, 'error', e), 'message', e)}"
                row = dict(custom_id=res.custom_id, role=role, predicate=PRED["name"], unit_id=rid(i), value=None,
                           error=err, **extra)
            if row["value"] is None:
                failed[row["error"]] = failed.get(row["error"], 0) + 1
            out.append(row)
        jl_append(P_RESULTS, out)
        b["collected"] = True
        tmp = P_BATCHES + ".tmp"
        with open(tmp, "w", encoding="utf8") as f:
            for bb in batches:
                f.write(json.dumps(bb) + "\n")
        os.replace(tmp, P_BATCHES)
        ok = sum(r["value"] is not None for r in out)
        print(f"{b['batch_id']}: collected {ok}/{len(out)} ok" + (f"; failed {failed}" if failed else ""))
        if any(is_credit_error(e) for e in failed):
            print("some requests failed for lack of credit")
    return 0


def cmd_run(a):
    while True:
        done, pending, tries = done_and_pending()
        left = [c for c in all_cids() if c not in done]
        if not left:
            print(f"all {len(all_cids())} requests have a result")
            return 0
        resend = [c for c in left if c not in pending and tries.get(c, 0) < 2]
        if resend:
            rc = cmd_submit(a)
            if rc:
                return rc
        elif not pending:
            print(f"{len(left)} requests failed twice by batch; run retry")
            return 5
        time.sleep(a.every)
        cmd_collect(a)


def cmd_retry(a):
    seal_amendment()
    spent, est, _ = projection()
    if spent + est > CAP_USD:
        print("STOP: the projection exceeds the cap")
        return 4
    done, pending, _ = done_and_pending()
    left = [c for c in all_cids() if c not in done and c not in pending]
    rec = records()["L"]
    pool = make_pool()
    rows = []
    for c in left:
        role, i = split_cid(c)
        msg = pool.call(lambda cl: cl.messages.create(**request_params(role, rec[i], max_tokens=16000)))
        rows.append(_row(c, msg, dict(direct=True, key=pool.label)))
        print(f"retry {c}: ok={rows[-1]['value'] is not None} err={rows[-1]['error']}")
    jl_append(P_RESULTS, rows)
    return 0


def best():
    b = {}
    for r in jl_read(P_RESULTS):
        if r.get("value") is not None:
            b[r["custom_id"]] = r
    return b


def cmd_status(a):
    b = best()
    done, pending, _ = done_and_pending()
    n = {role: sum(1 for c in b if split_cid(c)[0] == role) for role in ("oracle", "proxy")}
    pc = per_call_usd(list(b.values()))
    print(f"oracle {n['oracle']}/{NL}, proxy {n['proxy']}/{NL}; pending {len(pending)}; "
          f"spent ${spent_usd():.4f} (smoke included); mean Batch $ per call {pc}")


def cmd_export(a):
    b = best()
    out = os.path.join(WL, "all")
    os.makedirs(out, exist_ok=True)
    rows, miss_o, miss_p = [], 0, 0
    for i in range(NL):
        o, p = b.get(cid("oracle", i)), b.get(cid("proxy", i))
        miss_o += o is None
        miss_p += p is None
        if o is not None:
            rows.append([rid(i), o["value"], f"{p['value']:.2f}" if p is not None else "0.50"])
    if miss_o:
        raise SystemExit(f"{miss_o} reviews have no Opus label: W5 is not complete")
    write_csv(os.path.join(out, f"{PRED['name']}.csv"), ["unit_id", "oracle", "proxy_haiku"], rows)
    shutil.copyfile(os.path.join(W4, "units.csv"), os.path.join(out, "units.csv"))
    shutil.copyfile(os.path.join(W4, "same_movie_same_verdict.csv"), os.path.join(out, "same_movie_same_verdict.csv"))
    pc = per_call_usd([r for r in b.values()])
    c_o, c_h = pc["oracle"] / UNIT_USD, pc["proxy"] / UNIT_USD
    tok = {role: {k: sum(r["usage"][k] for r in b.values() if r["role"] == role) for k in ("input_tokens",
                                                                                           "output_tokens")}
           for role in ("oracle", "proxy")}
    spec = {"name": "W5 Rotten Tomatoes filter then join (all)", "units": "units.csv",
            "notes": {"dataset": "W4's universe: Rotten Tomatoes critic reviews (Kaggle andrezaza/clapper-massive-"
                                 "rotten-tomatoes-movies-and-reviews, v4), 300 x 300 pairs, 10 movies",
                      "license": "marked CC0 on Kaggle; scraped from rottentomatoes.com, texts belong to their "
                                 "authors; this folder holds IDs, labels and scores only",
                      "amendment": "amendments/2026-11-27_W5.md",
                      "plan": "mentions_acting on the left review (Haiku confidence, then Opus), then W4's "
                              "same_movie_same_verdict (MiniLM cosine, then W4's cached Opus label)",
                      "oracle_model": MODELS["oracle"], "proxy_model": MODELS["proxy"],
                      "join_file": "same_movie_same_verdict.csv is W4's export, unchanged (its gold column unused)",
                      "costs": (f"unit = one W4 Opus join call = ${UNIT_USD:.8f} (mean Batch $ over W4's 90,000 "
                                f"calls). Join: oracle 1, embedding 0. Filter per review: Opus c_O = {c_o:.6f}, "
                                f"Haiku c_H = {c_h:.6f} (mean Batch $ per call on this pass / unit). The filter is "
                                f"stored per pair, so its spec costs are per review / 300: every left review is in "
                                f"exactly 300 pairs with the same filter decision, which makes execution cost "
                                f"exact. Labels: run_replay.py --labels rows charges c_O once per distinct left "
                                f"review in a sample and 1 per sampled pair for the join."),
                      "filter_cost_per_review": {"oracle": c_o, "proxy": c_h},
                      "filter_usd_per_call_batch": pc, "filter_tokens": tok,
                      "proxy_missing_exported_as_0.5": miss_p,
                      "date": time.strftime("%Y-%m-%d")},
            "predicates": [
                {"name": PRED["name"], "file": f"{PRED['name']}.csv", "oracle_column": "oracle",
                 "score_columns": ["proxy_haiku"], "stage_costs": [c_h / NL], "oracle_cost": c_o / NL,
                 "broadcast": {"sep": "_", "part": 0}},
                {"name": "same_movie_same_verdict", "file": "same_movie_same_verdict.csv", "oracle_column": "oracle",
                 "score_columns": ["proxy_emb"], "stage_costs": [0.0], "oracle_cost": 1.0}]}
    json.dump(spec, open(os.path.join(out, "spec.json"), "w", encoding="utf8"), indent=2)
    print(f"wrote {os.path.relpath(out, ROOT).replace(os.sep, '/')}: {len(rows)} reviews, {miss_p} without a Haiku score; c_O = {c_o:.4f}, c_H = {c_h:.5f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("smoke", "submit", "collect", "retry", "status", "export"):
        sub.add_parser(c)
    s = sub.add_parser("run")
    s.add_argument("--every", type=float, default=60.0)
    a = ap.parse_args()
    sys.exit(globals()[f"cmd_{a.cmd}"](a) or 0)


if __name__ == "__main__":
    main()

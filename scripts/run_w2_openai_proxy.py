"""W2 with an OpenAI language model as the proxy (Opus stays the oracle); amendments/2026-11-27_gpt_proxy.md.

    python scripts/run_w2_openai_proxy.py selftest     # offline: request bodies, canned responses, cost arithmetic
    python scripts/run_w2_openai_proxy.py smoke        # 10 direct calls per model (5 pilot units x 2 predicates)
    python scripts/run_w2_openai_proxy.py quote        # tokens and $ per call per model, projected full pass, credit left
    python scripts/run_w2_openai_proxy.py submit       # one Batch chunk of the missing requests (needs BUDGET_USD > 0)
    python scripts/run_w2_openai_proxy.py wait --auto  # collect, and send the next chunk when none is in flight
    python scripts/run_w2_openai_proxy.py status
    python scripts/run_w2_openai_proxy.py retry        # still-missing requests as direct calls, larger token cap
    python scripts/run_w2_openai_proxy.py export       # workloads/W2/all_gptproxy (IDs, Opus labels, new scores)

Same system prompt, question, proxy instruction (confidence 0-100) and JSON schema as the Haiku proxy
(run_w2_wiki.request_params). Reuses the HTTP, pricing and cost functions of the H9 runner (run_w2_openai.py)
without changing that file. The key is read from api_keys.txt and never printed; requests and results stay in
data/W2_run/ (git-ignored); smoke answers are recorded but never printed or used.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import run_w2_wiki as w2      # noqa: E402  (texts, units, prompts, schemas, Claude results)
import run_w2_openai as h9    # noqa: E402  (http, _session, cost, cid; its own constants are left as they are)

# ---------------------------------------------------------------- fixed by the amendment
MODEL = "gpt-6-luna"                     # the rule: gpt-5-nano if luna fails the smoke test
FALLBACK = "gpt-5-nano"
SMOKE_MODELS = ["gpt-6-luna", "gpt-5-nano", "gpt-6.2-sol"]
REASONING_EFFORT = "low"                 # as the Haiku proxy
MAX_OUTPUT_TOKENS = 2000                 # as the Haiku proxy
ENDPOINT = "/v1/chat/completions"
# $ per 1M tokens (input, output, cached input), standard rates, developers.openai.com/api/docs/pricing, 2026-11-27.
# Batch is half of each (the page's Batch table lists exactly half).
h9.PRICES.update({"gpt-6-luna": (0.10, 0.50, 0.01), "gpt-5-nano": (0.05, 0.40, 0.005),
                  "gpt-6.2-sol": (2.00, 10.00, 0.10)})
BUDGET_USD = 40.0                        # user approval 2026-11-27: no cap; this only stops a pricing bug
CREDIT_USD = 50.0                        # the account's credit; spend of H9 and of this study both count
OPUS_PER_CALL = 0.00299                  # Opus mean $ per W2 call (8,352 calls), the oracle_cost unit
CHUNK_TOKENS = 1_100_000                 # estimated input tokens per batch, one batch in flight (as H9)
MAX_BATCH_ATTEMPTS = 3
NOT_PASS = {"smoke"}
TAG = "plancert W2 gpt proxy"

P_RESULTS = os.path.join(w2.RUN, "openai_proxy_results.jsonl")
P_BATCHES = os.path.join(w2.RUN, "openai_proxy_batches.jsonl")
P_REQDIR = os.path.join(w2.RUN, "openai_proxy_requests")
SCHEMA = w2.SCHEMAS["proxy"]
cid, split_cid = h9.cid, h9.split_cid    # same ids as H9 ("g<pred>-<unit index>"), kept in a separate file
N_PASS = None


def n_pass():
    return len(w2.read_ids(w2.P_UNITS)) * len(w2.PROMPTS["predicates"])


# ---------------------------------------------------------------- requests and responses
def user_text(pred, text):
    # identical to the Haiku proxy request (run_w2_wiki.request_params, role "proxy")
    return (f"Conversation:\n<conversation>\n{text}\n</conversation>\n\nQuestion: {pred['question']}\n\n"
            f"{w2.PROMPTS['proxy_instruction']}")


def body(pred, text, model=None, endpoint=None, max_tokens=None):
    model, endpoint, mt = model or MODEL, endpoint or ENDPOINT, max_tokens or MAX_OUTPUT_TOKENS
    if endpoint == "/v1/chat/completions":
        return {"model": model,
                "messages": [{"role": "system", "content": w2.PROMPTS["system"]},
                             {"role": "user", "content": user_text(pred, text)}],
                "reasoning_effort": REASONING_EFFORT, "max_completion_tokens": mt,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "proxy_score", "schema": SCHEMA, "strict": True}}}
    if endpoint == "/v1/responses":
        return {"model": model, "instructions": w2.PROMPTS["system"], "input": user_text(pred, text),
                "reasoning": {"effort": REASONING_EFFORT}, "max_output_tokens": mt, "store": False,
                "text": {"format": {"type": "json_schema", "name": "proxy_score", "schema": SCHEMA, "strict": True}}}
    raise ValueError(endpoint)


def parse(resp, endpoint=None):
    """(score in [0, 1] or None, error or None, model, usage). Reuses the H9 parser for usage, refusals and
    truncation, then reads confidence_yes instead of answer."""
    endpoint = endpoint or ENDPOINT
    _, err, model, usage = h9.parse(resp, endpoint)
    if err and not err.startswith("parse error"):
        return None, err, model, usage
    if endpoint == "/v1/chat/completions":
        text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content")
    else:
        text = next((c.get("text") for it in resp.get("output") or [] if it.get("type") == "message"
                     for c in it.get("content") or [] if c.get("type") == "output_text"), None)
    try:
        return min(100, max(0, int(json.loads(text)["confidence_yes"]))) / 100.0, None, model, usage
    except (ValueError, KeyError, TypeError) as e:
        return None, f"parse error: {e}", model, usage


def model_ok(model, want=None):
    want = want or MODEL
    return bool(model) and re.fullmatch(re.escape(want) + r"(-\d{4}-\d{2}-\d{2})?", model) is not None


def cost(r, conservative=False):
    return h9.cost(r["usage"], batch=r.get("batch", True), conservative=conservative, model=r.get("model"))


def spent_here(conservative=False):
    return sum(cost(r, conservative) for r in w2.jl_read(P_RESULTS) if r.get("usage"))


def spent_h9(conservative=False):
    return h9.spent_so_far(conservative)


# ---------------------------------------------------------------- bookkeeping
def done_and_pending():
    done = {r["custom_id"] for r in w2.jl_read(P_RESULTS) if r.get("value") is not None and r["batch_id"] not in NOT_PASS}
    pending = set()
    for b in w2.jl_read(P_BATCHES):
        if not b.get("collected"):
            pending.update(b["custom_ids"])
    return done, pending


def todo_list(ids):
    done, pending = done_and_pending()
    return [(p, u) for u in ids for p in w2.PROMPTS["predicates"] if cid(p["name"], u) not in done | pending]


def batch_todo(ids):
    tries = {}
    for r in w2.jl_read(P_RESULTS):
        if r["batch_id"] not in NOT_PASS:
            tries[r["custom_id"]] = tries.get(r["custom_id"], 0) + 1
    return [(p, u) for p, u in todo_list(ids) if tries.get(cid(p["name"], u), 0) < MAX_BATCH_ATTEMPTS]


def est_tokens():
    """Estimated input tokens per request: H9's measured OpenAI input tokens on the same (predicate, unit), whose
    prompt differs only in the last instruction line, plus 5%."""
    got = {r["custom_id"]: r["usage"]["input_tokens"] for r in w2.jl_read(h9.P_RESULTS)
           if r.get("usage") and r["batch_id"] not in h9.NOT_PASS}
    return lambda p, u: int(got.get(cid(p["name"], u), 1500) * 1.05) + 1


def rewrite_batches(batches):
    tmp = P_BATCHES + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        for b in batches:
            f.write(json.dumps(b) + "\n")
    os.replace(tmp, P_BATCHES)


# ---------------------------------------------------------------- commands
def cmd_selftest(a):
    T = w2.texts()
    u = w2.read_ids(w2.P_PILOT)[0]
    p = w2.PROMPTS["predicates"][0]
    for ep in ("/v1/chat/completions", "/v1/responses"):
        assert json.dumps(body(p, T[u], endpoint=ep))
    chat = {"model": MODEL + "-2026-11-01", "usage": {"prompt_tokens": 700, "completion_tokens": 9},
            "choices": [{"finish_reason": "stop", "message": {"content": '{"confidence_yes": 135}'}}]}
    v, e, m, us = parse(chat)
    assert v == 1.0 and e is None and model_ok(m), (v, e, m)
    resp = {"model": MODEL, "status": "completed", "usage": {"input_tokens": 700, "output_tokens": 9},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"confidence_yes": 35}'}]}]}
    assert parse(resp, "/v1/responses")[:2] == (0.35, None)
    assert parse({"choices": [{"finish_reason": "length", "message": {"content": None}}]})[1] == "max_tokens"
    assert parse({"choices": [{"finish_reason": "stop", "message": {"content": '{"answer": true}'}}]})[1].startswith("parse")
    assert not model_ok(MODEL + "-mini") and not model_ok("gpt-6.2-sol")
    # luna Batch, 6,078,142 in / 100,224 out (H9's usage on the same calls): about $0.33
    tot = h9.cost({"input_tokens": 6078142, "output_tokens": 100224}, batch=True, model="gpt-6-luna")
    assert abs(tot - (6078142 * 0.05 + 100224 * 0.25) / 1e6) < 1e-9, tot
    assert "confidence_yes" in user_text(p, "x") and SCHEMA["required"] == ["confidence_yes"]
    print(f"selftest ok: {MODEL}, {ENDPOINT}, {n_pass()} requests in a full pass; luna at H9's usage ${tot:.3f}")


def cmd_smoke(a):
    """Direct calls (standard prices) on the first --units pilot units, both predicates, per model. Prints tokens,
    errors and dollars only; answers are stored with batch_id 'smoke' and never shown or used."""
    T = w2.texts()
    units = w2.read_ids(w2.P_PILOT)[:a.units]
    s = h9._session()
    for model in [m.strip() for m in a.models.split(",")]:
        endpoint, k = ENDPOINT, 0
        try:
            for u in units:
                for p in w2.PROMPTS["predicates"]:
                    try:
                        r = h9.http(s, "POST", endpoint, json=body(p, T[u], model, endpoint))
                    except SystemExit as e:
                        if k or endpoint != "/v1/chat/completions":
                            raise
                        print(f"{model}: {str(e)[:300]}; trying /v1/responses", flush=True)
                        endpoint = "/v1/responses"
                        r = h9.http(s, "POST", endpoint, json=body(p, T[u], model, endpoint))
                    v, err, m, us = parse(r.json(), endpoint)
                    if not model_ok(m, model):
                        v, err = None, f"model mismatch: {m}"
                    w2.jl_append(P_RESULTS, [{"custom_id": cid(p["name"], u), "predicate": p["name"], "unit_id": u,
                                              "batch_id": "smoke", "value": v, "error": err, "model": m,
                                              "smoke_model": model, "usage": us, "batch": False,
                                              "endpoint": endpoint, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}])
                    k += 1
                    print(f"{model} call {k}: parsed={v is not None} err={err} usage={us}", flush=True)
        except SystemExit as e:
            w2.jl_append(P_RESULTS, [{"custom_id": "-", "batch_id": "smoke", "value": None, "smoke_model": model,
                                      "error": f"stopped: {str(e)[:300]}", "endpoint": endpoint}])
            print(f"{model}: stopped after {k} calls: {str(e)[:300]}", flush=True)
    cmd_quote(a)


def cmd_quote(a):
    """Per smoke model: tokens and $ per call, the projected full pass at Batch prices (expected and conservative),
    and whether it passes the smoke rule; then what H9 and this study have spent and the credit left."""
    n = n_pass()
    rows = [r for r in w2.jl_read(P_RESULTS) if r["batch_id"] == "smoke"]
    h9_in, h9_out = 6078142, 100224     # H9's measured usage on the same 8,352 calls (oracle prompt)
    print(f"Quote for {n} Batch calls (smoke: direct calls at standard prices)")
    for model in dict.fromkeys(r["smoke_model"] for r in rows):
        rs = [r for r in rows if r["smoke_model"] == model and r.get("usage")]
        stopped = [r for r in rows if r["smoke_model"] == model and r["custom_id"] == "-"]
        bad = [r for r in rs if r["value"] is None]
        ok = bool(rs) and not bad and not stopped
        if not rs:
            print(f"- {model}: no completed call ({stopped[0]['error'] if stopped else ''}) -> FAILS smoke rule")
            continue
        k = len(rs)
        mean = {f: sum(r["usage"].get(f, 0) for r in rs) / k
                for f in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")}
        paid = sum(cost(r) for r in rs)
        per_b = sum(h9.cost(r["usage"], batch=True, model=r["model"]) for r in rs) / k
        per_c = sum(h9.cost(r["usage"], batch=True, conservative=True, model=r["model"]) for r in rs) / k
        pin, pout, _ = h9.PRICES[h9.price_key(rs[0]["model"])]
        h9proj = (h9_in * pin + h9_out * pout) / 1e6 * 0.5
        # worst case: H9's inputs charged as cache writes, every call using its mean output plus 3x headroom
        worst = (h9_in * pin * 1.25 + max(h9_out, mean["output_tokens"] * n) * 3 * pout) / 1e6 * 0.5
        print(f"- {model} (API reports {rs[0]['model']}, {rs[0]['endpoint']}): {k} calls, "
              f"{'passes' if ok else 'FAILS'} smoke rule ({len(bad)} unparsed/errored"
              f"{', stopped' if stopped else ''}); mean tokens in {mean['input_tokens']:.0f} "
              f"(cached {mean['cached_tokens']:.0f}), out {mean['output_tokens']:.1f} "
              f"(reasoning {mean['reasoning_tokens']:.1f})")
        print(f"    per call: ${paid / k:.6f} standard (paid), ${per_b:.6f} Batch, ${per_c:.6f} Batch conservative; "
              f"smoke spend ${paid:.4f}")
        print(f"    full pass: expected ${per_b * n:.2f}, conservative ${per_c * n:.2f}; "
              f"at H9's token counts ${h9proj:.2f}, worst case ${worst:.2f}; "
              f"stage cost {per_b / OPUS_PER_CALL:.4f} (Haiku 0.0234)")
    sh, sc = spent_here(), spent_here(True)
    hh, hc = spent_h9(), spent_h9(True)
    print(f"spent: this study ${sh:.4f} (conservative ${sc:.4f}); H9 ${hh:.2f} (conservative ${hc:.2f}); "
          f"credit left of ${CREDIT_USD:.0f}: ${CREDIT_USD - sh - hh:.2f} (conservative ${CREDIT_USD - sc - hc:.2f}); "
          f"budget cap BUDGET_USD = ${BUDGET_USD:.2f}")


def cmd_submit(a):
    ids = w2.read_ids(w2.P_UNITS)
    if BUDGET_USD <= 0:
        raise SystemExit("BUDGET_USD is 0: the user has not approved a cap (amendment rule); nothing was sent")
    _, pending = done_and_pending()
    if pending:
        print(f"a batch is still in flight ({len(pending)} requests): one at a time")
        return False
    todo = batch_todo(ids)
    if not todo:
        print("nothing to submit by batch: every request has a score or has used its batch attempts (see retry)")
        return False
    measured = [h9.cost(r["usage"], batch=True, conservative=True, model=r["model"]) for r in w2.jl_read(P_RESULTS)
                if r.get("usage") and model_ok(r.get("model"))]
    if not measured:
        raise SystemExit(f"no measured {MODEL} call yet: run smoke first")
    per_call = sum(measured) / len(measured)
    projected = spent_here(True) + per_call * len(todo)
    tok = est_tokens()
    chunk, total = [], 0
    for p, u in todo:
        t = tok(p, u)
        if chunk and total + t > a.chunk_tokens:
            break
        chunk.append((p, u))
        total += t
    print(f"budget guard: ${per_call:.6f} per call; spent ${spent_here(True):.4f}; {len(todo)} left; projected "
          f"${projected:.2f} of ${BUDGET_USD:.2f}; this batch {len(chunk)} requests, ~{total:,} input tokens", flush=True)
    if projected > BUDGET_USD:
        raise SystemExit("stopped: the projection exceeds the cap (amendment rule); nothing was sent")
    T = w2.texts()
    s = h9._session()
    os.makedirs(P_REQDIR, exist_ok=True)
    path = os.path.join(P_REQDIR, time.strftime("%Y%m%dT%H%M%S") + ".jsonl")
    with open(path, "w", encoding="utf8") as f:
        for p, u in chunk:
            f.write(json.dumps({"custom_id": cid(p["name"], u), "method": "POST", "url": ENDPOINT,
                                "body": body(p, T[u])}) + "\n")
    with open(path, "rb") as fh:
        up = h9.http(s, "POST", "/v1/files", data={"purpose": "batch"},
                     files={"file": (os.path.basename(path), fh, "application/jsonl")}).json()
    bt = h9.http(s, "POST", "/v1/batches", json={"input_file_id": up["id"], "endpoint": ENDPOINT,
                                                 "completion_window": "24h", "metadata": {"study": TAG}}).json()
    w2.jl_append(P_BATCHES, [{"batch_id": bt["id"], "input_file_id": up["id"], "endpoint": ENDPOINT, "model": MODEL,
                              "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "created_at_api": bt.get("created_at"),
                              "custom_ids": [cid(p["name"], u) for p, u in chunk], "collected": False}])
    print(f"submitted {len(chunk)} requests as {bt['id']} ({bt.get('status')})", flush=True)
    return True


def _rows_from_file(s, file_id, batch_id, endpoint):
    out = []
    for line in h9.http(s, "GET", f"/v1/files/{file_id}/content").text.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        pred, unit = split_cid(d["custom_id"])
        row = {"custom_id": d["custom_id"], "predicate": pred, "unit_id": unit, "batch_id": batch_id,
               "value": None, "batch": True, "endpoint": endpoint}
        resp = d.get("response") or {}
        if d.get("error") or resp.get("status_code", 200) != 200:
            err = d.get("error") or (resp.get("body") or {}).get("error") or {}
            row["error"] = f"errored: {err.get('code', '')} {err.get('message', '')}".strip()
        else:
            v, e, m, us = parse(resp["body"], endpoint)
            if not model_ok(m):
                v, e = None, f"model mismatch: {m}"
            row.update(value=v, error=e, model=m, usage=us)
        out.append(row)
    return out


def cmd_collect(a):
    s = h9._session()
    batches = w2.jl_read(P_BATCHES)
    have = {r["batch_id"] for r in w2.jl_read(P_RESULTS)}
    changed = False
    for b in batches:
        if b.get("collected"):
            continue
        if b["batch_id"] in have:
            b["collected"] = changed = True
            continue
        info = h9.http(s, "GET", f"/v1/batches/{b['batch_id']}").json()
        st, rc = info.get("status"), info.get("request_counts") or {}
        if st in ("validating", "in_progress", "finalizing", "cancelling"):
            print(f"{b['batch_id']}: {st} ({rc.get('completed', 0)} done, {rc.get('failed', 0)} failed of "
                  f"{rc.get('total', '?')})", flush=True)
            continue
        out = []
        for fid in (info.get("output_file_id"), info.get("error_file_id")):
            if fid:
                out += _rows_from_file(s, fid, b["batch_id"], b.get("endpoint", ENDPOINT))
        if st == "failed":
            errs = (info.get("errors") or {}).get("data") or []
            b["failure"] = "; ".join(f"{e.get('code')}: {e.get('message')}" for e in errs)[:500]
            print(f"{b['batch_id']}: failed ({b['failure']}); its requests will be sent again by submit")
        w2.jl_append(P_RESULTS, out)
        b.update(collected=True, final_status=st)
        changed = True
        bad = {}
        for r in out:
            if r["value"] is None:
                bad[r["error"]] = bad.get(r["error"], 0) + 1
        print(f"{b['batch_id']}: {st}, collected {sum(r['value'] is not None for r in out)}/{len(b['custom_ids'])}"
              + (f"; failed {bad}" if bad else ""), flush=True)
    if changed:
        rewrite_batches(batches)


def cmd_status(a):
    res = w2.jl_read(P_RESULTS)
    done, pending = done_and_pending()
    print(f"{MODEL}: {len(done)} of {n_pass()} scored; {len(pending)} in unfinished batches; "
          f"{sum(1 for r in res if r['batch_id'] not in NOT_PASS and r.get('value') is None)} failed attempts")
    print(f"spent here ${spent_here():.4f} (conservative ${spent_here(True):.4f}), cap ${BUDGET_USD:.2f}; "
          f"credit left ${CREDIT_USD - spent_here() - spent_h9():.2f}")
    ok = [r for r in res if r.get("value") is not None and r["batch_id"] not in NOT_PASS]
    if ok:
        c = sum(cost(r) for r in ok) / len(ok)
        print(f"per call ${c:.6f} as billed, stage cost {c / OPUS_PER_CALL:.4f}; "
              f"{sum(r['usage']['input_tokens'] for r in ok) / len(ok):.0f} in / "
              f"{sum(r['usage']['output_tokens'] for r in ok) / len(ok):.1f} out tokens per call")


def cmd_retry(a):
    if BUDGET_USD <= 0:
        raise SystemExit("BUDGET_USD is 0: not approved")
    todo = todo_list(w2.read_ids(w2.P_UNITS))
    print(f"{len(todo)} requests missing")
    T = w2.texts()
    s = h9._session()
    for p, u in todo:
        if spent_here(True) > BUDGET_USD:
            raise SystemExit("stopped: cap reached")
        r = h9.http(s, "POST", ENDPOINT, json=body(p, T[u], max_tokens=a.max_tokens))
        v, e, m, us = parse(r.json())
        if not model_ok(m):
            v, e = None, f"model mismatch: {m}"
        w2.jl_append(P_RESULTS, [{"custom_id": cid(p["name"], u), "predicate": p["name"], "unit_id": u,
                                  "batch_id": f"direct-max{a.max_tokens}", "value": v, "error": e, "model": m,
                                  "usage": us, "batch": False, "endpoint": ENDPOINT}])
        print(f"{cid(p['name'], u)}: parsed={v is not None} err={e}")


def cmd_export(a):
    ids = w2.read_ids(w2.P_UNITS)
    gpt = {}
    for r in w2.jl_read(P_RESULTS):
        if r.get("value") is not None and r["batch_id"] not in NOT_PASS and model_ok(r.get("model")):
            gpt[(r["predicate"], r["unit_id"])] = r
    opus = {}
    with open(os.path.join(w2.WL, "all", "spec.json"), encoding="utf8") as f:
        base = json.load(f)
    for p in base["predicates"]:
        with open(os.path.join(w2.WL, "all", p["file"]), encoding="utf8") as f:
            for row in csv.DictReader(f):
                opus[(p["name"], row["unit_id"])] = row["oracle"]
    lacking = [u for u in ids if any((p["name"], u) not in gpt or (p["name"], u) not in opus
                                     for p in w2.PROMPTS["predicates"])]
    if lacking and not a.drop_missing:
        raise SystemExit(f"{len(lacking)} units lack a score; finish the pass or use --drop-missing")
    ids = [u for u in ids if u not in set(lacking)]
    per_call = sum(cost(r) for r in gpt.values()) / len(gpt)
    stage = round(per_call / OPUS_PER_CALL, 6)
    out = os.path.join(w2.WL, "all_gptproxy")
    os.makedirs(out, exist_ok=True)
    preds = []
    for p in w2.PROMPTS["predicates"]:
        with open(os.path.join(out, f"{p['name']}.csv"), "w", newline="", encoding="utf8") as f:
            wr = csv.writer(f)
            wr.writerow(["unit_id", "oracle", "proxy_gpt"])
            for u in ids:
                wr.writerow([u, opus[(p["name"], u)], gpt[(p["name"], u)]["value"]])
        preds.append({"name": p["name"], "file": f"{p['name']}.csv", "oracle_column": "oracle",
                      "score_columns": ["proxy_gpt"], "stage_costs": [stage], "oracle_cost": 1.0,
                      "oracle2_column": None})
    with open(os.path.join(out, "units.csv"), "w", newline="", encoding="utf8") as f:
        wr = csv.writer(f)
        wr.writerow(["unit_id"])
        wr.writerows([[u] for u in ids])
    spec = {"name": "W2 CGA-WIKI two filters (all_gptproxy)", "units": "units.csv",
            "notes": {"dataset": base["notes"]["dataset"], "license": base["notes"]["license"],
                      "oracle_model": base["notes"]["oracle_model"], "proxy_model": MODEL,
                      "amendment": "amendments/2026-11-27_gpt_proxy.md",
                      "mean_cost_per_call_usd": {MODEL: per_call, "opus": OPUS_PER_CALL},
                      "dropped_units_without_score": lacking,
                      "costs": "oracle = 1; proxy stage cost = measured mean $ per call / Opus $0.00299",
                      "date": time.strftime("%Y-%m-%d")},
            "predicates": preds}
    with open(os.path.join(out, "spec.json"), "w", encoding="utf8") as f:
        json.dump(spec, f, indent=2)
    print(f"wrote {os.path.relpath(out, ROOT).replace(os.sep, '/')}: {len(ids)} units, stage cost {stage} (${per_call:.6f} per call); dropped {len(lacking)}")


def cmd_wait(a):
    t_end = time.time() + a.hours * 3600
    while True:
        cmd_collect(a)
        if not any(not b.get("collected") for b in w2.jl_read(P_BATCHES)):
            if not a.auto:
                break
            try:
                if not cmd_submit(a):
                    break
            except SystemExit as e:
                print(e)
                break
        if time.time() > t_end:
            print("stopped waiting: batches still unfinished")
            break
        time.sleep(a.every)
    cmd_status(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    s = sub.add_parser("smoke"); s.add_argument("--models", default=",".join(SMOKE_MODELS))
    s.add_argument("--units", type=int, default=5, help="pilot units per model, both predicates each")
    sub.add_parser("quote")
    s = sub.add_parser("submit"); s.add_argument("--chunk-tokens", dest="chunk_tokens", type=int, default=CHUNK_TOKENS)
    sub.add_parser("collect")
    s = sub.add_parser("wait"); s.add_argument("--every", type=int, default=300)
    s.add_argument("--hours", type=float, default=25.0); s.add_argument("--auto", action="store_true")
    s.add_argument("--chunk-tokens", dest="chunk_tokens", type=int, default=CHUNK_TOKENS)
    sub.add_parser("status")
    s = sub.add_parser("retry"); s.add_argument("--max-tokens", dest="max_tokens", type=int, default=16000)
    s = sub.add_parser("export"); s.add_argument("--drop-missing", dest="drop_missing", action="store_true")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()

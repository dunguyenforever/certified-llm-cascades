"""W2 second oracle family (P2 / H9): the oracle prompt of W2 sent to an OpenAI model (resumable).

    python scripts/run_w2_openai.py selftest           # offline: build request bodies, parse canned responses
    python scripts/run_w2_openai.py smoke              # 2 live calls (one pilot unit, both predicates)
    python scripts/run_w2_openai.py submit             # all 8,352 (predicate, unit) requests, in Batch API chunks
    python scripts/run_w2_openai.py collect            # download finished batches (run again until done)
    python scripts/run_w2_openai.py status             # progress and dollars spent
    python scripts/run_w2_openai.py retry              # still-missing requests as direct calls, larger token cap
    python scripts/run_w2_openai.py export             # workloads/W2/all_gpt and all_gptref for build_universe.py

Settings are fixed by the amendment of 2026-11-26 in HYPOTHESES.md (section 8): same system prompt, question and
oracle instruction as the Opus oracle, the same yes/no JSON schema, one call per (predicate, unit).
The key is read from the `OPENAI_API_KEY = ...` line of api_keys.txt and never printed.
Requests and results stay in data/W2_run/ (git-ignored); only IDs and labels are exported.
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
import run_w2_wiki as w2  # noqa: E402  (texts, units, prompts, schema, Claude results)
from plancert.keypool import openai_key  # noqa: E402

# ---------------------------------------------------------------- fixed by the amendment
MODEL = "gpt-6.2-sol"               # the account has a hard $50 credit; astra's input alone would be about $42
REASONING_EFFORT = "low"            # Opus ran at effort low; this model rejects "none"
ENDPOINT = "/v1/chat/completions"   # set by the smoke test before any batch; "/v1/responses" is the alternative
MAX_OUTPUT_TOKENS = 4000            # as the Opus oracle's max_tokens
# $ per 1M tokens (input, output, cached input), standard rates, read from developers.openai.com/api/docs/pricing
# on 2026-11-26. The Batch API is billed at half (its table lists the cached rate at half too).
PRICES = {"gpt-6.2-astra": (8.00, 40.00, None), "gpt-6.2-sol": (2.00, 10.00, 0.10),
          "gpt-6.1-sol": (2.00, 10.00, 0.10),   # cached rate from the caching guide's 0.05x for GPT-6.1 Sol
          "gpt-5.5-2026-04-23": (5.00, 30.00, 0.50)}
PILOT_MODELS = ["gpt-6.2-sol", "gpt-6.1-sol", "gpt-5.5-2026-04-23"]   # cost pilot only (amendment section 8)
BATCH_DISCOUNT = 0.5
CACHE_WRITE = 1.25                  # the caching guide says writes cost 1.25x input; usage does not report them
BUDGET_USD = 40.0                   # hard stop: spent + projected (conservative) must stay below this
MAX_PER_BATCH = 2000
# The account may hold at most 1,350,000 enqueued input tokens for this model (the provider's error for the first
# batch, 2026-11-26). So each batch is sized by estimated tokens, and only one batch is in flight at a time.
CHUNK_TOKENS = 1_100_000
TOKEN_RATIO = 0.575                 # OpenAI tokens per Opus token on the same requests (cost pilot)
MAX_BATCH_ATTEMPTS = 3              # a request is sent by batch at most 3 times; then `retry` (direct calls)
API = "https://api.openai.com"
NOT_PASS = {"smoke", "costpilot"}    # answers from these calls are never part of the pass or the export

P_RESULTS = os.path.join(w2.RUN, "openai_results.jsonl")
P_BATCHES = os.path.join(w2.RUN, "openai_batches.jsonl")
P_REQDIR = os.path.join(w2.RUN, "openai_requests")
SCHEMA = w2.SCHEMAS["oracle"]


# ---------------------------------------------------------------- ids and requests
def cid(pred_name, unit):
    return f"g{w2.PRED_NAMES.index(pred_name)}-{w2.unit_index()[unit]}"


def split_cid(custom_id):
    head, idx = custom_id.split("-")
    return w2.PRED_NAMES[int(head[1:])], list(w2.unit_index())[int(idx)]


def user_text(pred, text):
    # identical to the Opus oracle request (run_w2_wiki.request_params)
    return (f"Conversation:\n<conversation>\n{text}\n</conversation>\n\nQuestion: {pred['question']}\n\n"
            f"{w2.PROMPTS['oracle_instruction']}")


def body(pred, text, endpoint=None, max_tokens=None):
    endpoint = endpoint or ENDPOINT
    mt = max_tokens or MAX_OUTPUT_TOKENS
    if endpoint == "/v1/chat/completions":
        return {"model": MODEL,
                "messages": [{"role": "system", "content": w2.PROMPTS["system"]},
                             {"role": "user", "content": user_text(pred, text)}],
                "reasoning_effort": REASONING_EFFORT, "max_completion_tokens": mt,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "oracle_answer", "schema": SCHEMA, "strict": True}}}
    if endpoint == "/v1/responses":
        return {"model": MODEL, "instructions": w2.PROMPTS["system"], "input": user_text(pred, text),
                "reasoning": {"effort": REASONING_EFFORT}, "max_output_tokens": mt, "store": False,
                "text": {"format": {"type": "json_schema", "name": "oracle_answer", "schema": SCHEMA, "strict": True}}}
    raise ValueError(endpoint)


def parse(resp, endpoint=None):
    """(value 0/1 or None, error or None, model, usage{input_tokens, output_tokens, reasoning_tokens})."""
    endpoint = endpoint or ENDPOINT
    model = resp.get("model")
    u = resp.get("usage") or {}
    if endpoint == "/v1/chat/completions":
        usage = {"input_tokens": u.get("prompt_tokens", 0) or 0, "output_tokens": u.get("completion_tokens", 0) or 0,
                 "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                 "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0}
        ch = (resp.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        if msg.get("refusal"):
            return None, "refusal", model, usage
        if ch.get("finish_reason") == "length":
            return None, "max_tokens", model, usage
        text = msg.get("content")
    else:
        usage = {"input_tokens": u.get("input_tokens", 0) or 0, "output_tokens": u.get("output_tokens", 0) or 0,
                 "cached_tokens": (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0,
                 "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0}
        if resp.get("status") == "incomplete":
            reason = (resp.get("incomplete_details") or {}).get("reason", "incomplete")
            return None, "max_tokens" if reason == "max_output_tokens" else reason, model, usage
        text = None
        for item in resp.get("output") or []:
            if item.get("type") != "message":
                continue
            for c in item.get("content") or []:
                if c.get("type") == "refusal":
                    return None, "refusal", model, usage
                if c.get("type") == "output_text":
                    text = c.get("text")
    if text is None:
        return None, "no text", model, usage
    try:
        return int(bool(json.loads(text)["answer"])), None, model, usage
    except (ValueError, KeyError, TypeError) as e:
        return None, f"parse error: {e}", model, usage


def model_ok(model):
    # the API may report the dated snapshot behind the alias (MODEL-YYYY-MM-DD); accept that and nothing else,
    # so a variant such as MODEL-healthcare never counts
    return bool(model) and re.fullmatch(re.escape(MODEL) + r"(-\d{4}-\d{2}-\d{2})?", model) is not None


def price_key(model):
    """PRICES key for a model name as the API reports it (alias, or alias plus a date)."""
    for k in PRICES:
        if model and re.fullmatch(re.escape(k) + r"(-\d{4}-\d{2}-\d{2})?", model):
            return k
    return MODEL


def cost(usage, batch=True, conservative=False, model=None):
    """Dollars for one call from its reported usage. conservative=True also charges every uncached input token as a
    cache write (1.25x), which the usage report does not show; the budget guard uses that version."""
    pin, pout, pcache = PRICES[price_key(model) if model else MODEL]
    cached = usage.get("cached_tokens", 0) or 0
    fresh = max(0, usage.get("input_tokens", 0) - cached)
    d = (fresh * pin * (CACHE_WRITE if conservative else 1.0) + cached * (pcache if pcache is not None else pin)
         + usage.get("output_tokens", 0) * pout) / 1e6
    return d * (BATCH_DISCOUNT if batch else 1.0)


def spent_so_far(conservative=True):
    """Every call on this account for P2, whatever the model (cost pilot included), at that model's prices."""
    return sum(cost(r["usage"], batch=r.get("batch", True), conservative=conservative, model=r.get("model"))
               for r in w2.jl_read(P_RESULTS) if r.get("usage"))


# ---------------------------------------------------------------- HTTP
def _session():
    import requests
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {openai_key()}"
    return s


def http(s, method, path, tries=6, **kw):
    for k in range(tries):
        r = s.request(method, API + path, timeout=kw.pop("timeout", 600), **kw)
        if r.status_code in (429, 500, 502, 503, 504) and k < tries - 1:
            wait = float(r.headers.get("retry-after", 0) or 0) or min(60, 2 ** k * 2)
            print(f"  HTTP {r.status_code} on {path}; retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
            continue
        if r.status_code >= 400:
            raise SystemExit(f"HTTP {r.status_code} on {method} {path}: {r.text[:800]}")
        return r
    raise SystemExit(f"gave up on {method} {path}")


# ---------------------------------------------------------------- bookkeeping
def done_and_pending():
    # smoke-test answers are not part of the pass: the full pass asks every (predicate, unit) again
    done = {r["custom_id"] for r in w2.jl_read(P_RESULTS) if r.get("value") is not None and r["batch_id"] not in NOT_PASS}
    pending = set()
    for b in w2.jl_read(P_BATCHES):
        if not b.get("collected"):
            pending.update(b["custom_ids"])
    return done, pending


def todo_list(ids):
    """Missing requests, ordered by unit so the two questions about one conversation are next to each other: they
    share the system prompt and the conversation as a prefix, which lets the provider's prompt cache serve the second."""
    done, pending = done_and_pending()
    return [(p, u) for u in ids for p in w2.PROMPTS["predicates"] if cid(p["name"], u) not in done | pending]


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
        b = body(p, T[u], ep)
        assert b["model"] == MODEL and json.dumps(b)
        chat = {"model": MODEL + "-2026-01-01", "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                "completion_tokens_details": {"reasoning_tokens": 3}},
                "choices": [{"finish_reason": "stop", "message": {"content": '{"answer": true}'}}]}
        resp = {"model": MODEL, "status": "completed", "usage": {"input_tokens": 10, "output_tokens": 5},
                "output": [{"type": "reasoning"}, {"type": "message",
                           "content": [{"type": "output_text", "text": '{"answer": false}'}]}]}
        v, e, m, us = parse(chat if ep.endswith("completions") else resp, ep)
        assert e is None and v == (1 if ep.endswith("completions") else 0) and model_ok(m), (ep, v, e, m)
    v, e, _, _ = parse({"choices": [{"finish_reason": "length", "message": {"content": None}}]}, "/v1/chat/completions")
    assert v is None and e == "max_tokens"
    v, e, _, _ = parse({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, "/v1/responses")
    assert v is None and e == "max_tokens"
    assert model_ok(MODEL) and model_ok(MODEL + "-2026-12-11")
    assert not model_ok(MODEL + "-healthcare") and not model_ok("gpt-4o") and not model_ok(None)
    assert split_cid(cid(p["name"], u)) == (p["name"], u)
    us = {"input_tokens": 1300, "output_tokens": 200, "cached_tokens": 1152}
    assert cost(us) < cost({**us, "cached_tokens": 0}) < cost({**us, "cached_tokens": 0}, conservative=True)
    global done_and_pending
    real = done_and_pending
    done_and_pending = lambda: (set(), set())            # ordering check on an empty state, whatever is running
    try:
        order = todo_list(w2.read_ids(w2.P_UNITS)[:2])
    finally:
        done_and_pending = real
    assert [u_ for _, u_ in order[:2]] == [order[0][1]] * 2, "the two questions of a unit must be adjacent"
    n = len(w2.read_ids(w2.P_UNITS)) * len(w2.PROMPTS["predicates"])
    print(f"selftest ok: {MODEL}, {ENDPOINT}, {n} requests in a full pass")


def cmd_smoke(a):
    """Direct calls (standard prices) on the first --units pilot units, both questions each; checks the endpoint and
    measures tokens per call. Answers are recorded with batch_id 'smoke' and are not used."""
    T = w2.texts()
    units = w2.read_ids(w2.P_PILOT)[:a.units]
    s = _session()
    rows = []
    for u in units:
        for p in w2.PROMPTS["predicates"]:
            r = http(s, "POST", a.endpoint, json=body(p, T[u], a.endpoint))
            v, e, m, us = parse(r.json(), a.endpoint)
            print(f"{p['name']} unit {u}: value={v} err={e} model={m} usage={us} cost=${cost(us, batch=False):.4f}",
                  flush=True)
            row = {"custom_id": cid(p["name"], u), "predicate": p["name"], "unit_id": u, "batch_id": "smoke",
                   "value": v if model_ok(m) else None, "error": e if model_ok(m) else f"model mismatch: {m}",
                   "model": m, "usage": us, "batch": False, "endpoint": a.endpoint}
            w2.jl_append(P_RESULTS, [row])
            rows.append(row)
    n = len(w2.read_ids(w2.P_UNITS)) * len(w2.PROMPTS["predicates"])
    per = [cost(r["usage"], batch=True, conservative=True) for r in rows if r.get("usage")]
    if per:
        print(f"projected full pass at Batch prices (conservative, no cache reads beyond those seen): "
              f"${sum(per) / len(per) * n:.2f}; spent on the smoke test: ${spent_so_far(False):.2f}")


def cmd_costpilot(a):
    """Cost pilot (amendment section 8): direct calls on the first --units pilot units, both questions each, for each
    model in --models. Prints tokens and dollars only. The answers are stored (batch_id 'costpilot') but are not
    printed or compared with Opus or with each other, so the choice of the oracle cannot depend on them."""
    global MODEL
    T = w2.texts()
    units = w2.read_ids(w2.P_PILOT)[:a.units]
    n = len(w2.read_ids(w2.P_UNITS)) * len(w2.PROMPTS["predicates"])
    s = _session()
    chosen = MODEL
    report = []
    for model in [m.strip() for m in a.models.split(",")]:
        MODEL = model
        rows, endpoint = [], ENDPOINT
        try:
            for u in units:
                for p in w2.PROMPTS["predicates"]:
                    try:
                        r = http(s, "POST", endpoint, json=body(p, T[u], endpoint))
                    except SystemExit as e:
                        if rows or endpoint != "/v1/chat/completions":
                            raise
                        print(f"{model}: {e}; trying /v1/responses")
                        endpoint = "/v1/responses"
                        r = http(s, "POST", endpoint, json=body(p, T[u], endpoint))
                    v, err, m, us = parse(r.json(), endpoint)
                    row = {"custom_id": cid(p["name"], u), "predicate": p["name"], "unit_id": u,
                           "batch_id": "costpilot", "value": v, "error": err if model_ok(m) else f"model mismatch: {m}",
                           "model": m, "usage": us, "batch": False, "endpoint": endpoint}
                    w2.jl_append(P_RESULTS, [row])
                    rows.append(row)
        except SystemExit as e:
            print(f"{model}: stopped after {len(rows)} calls: {e}")
        if not rows:
            continue
        k = len(rows)
        mean = {f: sum(r["usage"][f] for r in rows) / k
                for f in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")}
        errs = {}
        for r in rows:
            if r["error"]:
                errs[r["error"]] = errs.get(r["error"], 0) + 1
        paid = sum(cost(r["usage"], batch=False, model=r["model"]) for r in rows)
        seen = sum(cost(r["usage"], batch=True, model=r["model"]) for r in rows) / k
        cons = sum(cost(r["usage"], batch=True, conservative=True, model=r["model"]) for r in rows) / k
        nocache = sum(cost({**r["usage"], "cached_tokens": 0}, batch=True, model=r["model"]) for r in rows) / k
        report.append((model, rows[0]["model"], endpoint, k, mean, errs, paid, seen * n, nocache * n, cons * n))
    MODEL = chosen
    print(f"\nCost pilot: {len(units)} pilot units x 2 questions per model; projections for {n} calls at Batch prices")
    for model, reported, ep, k, mean, errs, paid, p_seen, p_nocache, p_cons in report:
        print(f"- {model} (API reports {reported}, {ep}): {k} calls, mean tokens in {mean['input_tokens']:.0f} "
              f"(cached {mean['cached_tokens']:.0f}), out {mean['output_tokens']:.0f} "
              f"(reasoning {mean['reasoning_tokens']:.0f}); failed {errs or 0}; pilot cost ${paid:.3f}")
        print(f"    full pass: ${p_seen:.2f} with the cache hits seen here, ${p_nocache:.2f} with no cache, "
              f"${p_cons:.2f} if uncached input is also billed as a cache write")
    print(f"spent on P2 so far (all models): ${spent_so_far(False):.2f}")


def batch_todo(ids):
    """Missing requests that may still go by batch (fewer than MAX_BATCH_ATTEMPTS answered attempts so far)."""
    tries = {}
    for r in w2.jl_read(P_RESULTS):
        if r["batch_id"] not in NOT_PASS:
            tries[r["custom_id"]] = tries.get(r["custom_id"], 0) + 1
    return [(p, u) for p, u in todo_list(ids) if tries.get(cid(p["name"], u), 0) < MAX_BATCH_ATTEMPTS]


def est_tokens():
    """Estimated input tokens per (predicate, unit): Opus's measured input tokens times TOKEN_RATIO, plus 5%."""
    opus = {(r["predicate"], r["unit_id"]): r["usage"]["input_tokens"] for r in w2.jl_read(w2.P_RESULTS)
            if r.get("role") == "oracle" and r.get("usage")}
    return lambda p, u: int(opus.get((p["name"], u), 2500) * TOKEN_RATIO * 1.05) + 1


def cmd_submit(a):
    """Send one batch of the missing requests, at most CHUNK_TOKENS estimated input tokens, if no batch is in flight
    and the budget guard allows the whole remaining pass."""
    ids = w2.read_ids(w2.P_PILOT if a.set == "pilot" else w2.P_UNITS)
    _, pending = done_and_pending()
    if pending:
        print(f"a batch is still in flight ({len(pending)} requests): one at a time, because of the enqueued-token limit")
        return False
    todo = batch_todo(ids)
    if not todo:
        print("nothing to submit by batch: every request has an answer or has used its batch attempts (see retry)")
        return False
    # budget guard: conservative mean $ per call (Batch prices, uncached input charged as a cache write) from every
    # answer of this model so far, times every request still missing, plus what was already spent
    measured = [cost(r["usage"], batch=True, conservative=True) for r in w2.jl_read(P_RESULTS)
                if r.get("usage") and model_ok(r.get("model"))]
    if not measured:
        raise SystemExit("no measured calls yet: run smoke first, so the budget guard has a cost per call")
    per_call = sum(measured) / len(measured)
    projected = spent_so_far() + per_call * len(todo)
    tok = est_tokens()
    chunk, total = [], 0
    for p, u in todo:
        t = tok(p, u)
        if chunk and total + t > CHUNK_TOKENS:
            break
        chunk.append((p, u))
        total += t
    print(f"budget guard: ${per_call:.5f} per call; spent ${spent_so_far():.2f}; {len(todo)} requests left; "
          f"projected total ${projected:.2f} of ${BUDGET_USD:.2f}; this batch {len(chunk)} requests, "
          f"~{total:,} input tokens", flush=True)
    if projected > BUDGET_USD:
        raise SystemExit("stopped: the projection exceeds the budget (amendment rule); nothing was sent")
    T = w2.texts()
    s = _session()
    os.makedirs(P_REQDIR, exist_ok=True)
    for chunk in [chunk]:
        path = os.path.join(P_REQDIR, time.strftime("%Y%m%dT%H%M%S") + ".jsonl")
        with open(path, "w", encoding="utf8") as f:
            for p, u in chunk:
                f.write(json.dumps({"custom_id": cid(p["name"], u), "method": "POST", "url": ENDPOINT,
                                    "body": body(p, T[u])}) + "\n")
        with open(path, "rb") as fh:
            up = http(s, "POST", "/v1/files", data={"purpose": "batch"},
                      files={"file": (os.path.basename(path), fh, "application/jsonl")}).json()
        bt = http(s, "POST", "/v1/batches", json={"input_file_id": up["id"], "endpoint": ENDPOINT,
                                                  "completion_window": "24h",
                                                  "metadata": {"study": "plancert W2 P2/H9"}}).json()
        w2.jl_append(P_BATCHES, [{"batch_id": bt["id"], "input_file_id": up["id"], "endpoint": ENDPOINT,
                                  "model": MODEL, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "created_at_api": bt.get("created_at"),
                                  "custom_ids": [cid(p["name"], u) for p, u in chunk], "collected": False}])
        print(f"submitted {len(chunk)} requests as {bt['id']} ({bt.get('status')})", flush=True)
    return True


def _rows_from_file(s, file_id, batch_id, endpoint):
    out = []
    text = http(s, "GET", f"/v1/files/{file_id}/content").text
    for line in text.splitlines():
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
    s = _session()
    batches = w2.jl_read(P_BATCHES)
    have = {r["batch_id"] for r in w2.jl_read(P_RESULTS)}
    changed = False
    for b in batches:
        if b.get("collected"):
            continue
        if b["batch_id"] in have:
            b["collected"] = True
            changed = True
            continue
        info = http(s, "GET", f"/v1/batches/{b['batch_id']}").json()
        st = info.get("status")
        rc = info.get("request_counts") or {}
        if st in ("validating", "in_progress", "finalizing", "cancelling"):
            print(f"{b['batch_id']}: {st} ({rc.get('completed', 0)} done, {rc.get('failed', 0)} failed of "
                  f"{rc.get('total', '?')})")
            continue
        out = []
        for fid in (info.get("output_file_id"), info.get("error_file_id")):
            if fid:
                out += _rows_from_file(s, fid, b["batch_id"], b.get("endpoint", ENDPOINT))
        if st == "failed":
            errs = ((info.get("errors") or {}).get("data") or [])
            b["failure"] = "; ".join(f"{e.get('code')}: {e.get('message')}" for e in errs)[:500]
            print(f"{b['batch_id']}: failed ({b['failure']}); its requests will be sent again by submit")
        w2.jl_append(P_RESULTS, out)
        b["collected"] = True
        b["final_status"] = st
        changed = True
        ok = sum(r["value"] is not None for r in out)
        bad = {}
        for r in out:
            if r["value"] is None:
                bad[r["error"]] = bad.get(r["error"], 0) + 1
        print(f"{b['batch_id']}: {st}, collected {ok}/{len(b['custom_ids'])} ok"
              + (f"; failed {bad} (run submit again to resend)" if bad else ""))
    if changed:
        rewrite_batches(batches)


def cmd_status(a):
    res = w2.jl_read(P_RESULTS)
    ok = [r for r in res if r.get("value") is not None and r["batch_id"] not in NOT_PASS]   # the pass only
    done, pending = done_and_pending()
    n = len(w2.read_ids(w2.P_UNITS)) * len(w2.PROMPTS["predicates"])
    print(f"{MODEL} ({ENDPOINT}): {len({r['custom_id'] for r in ok})} of {n} answered; "
          f"{len(pending)} waiting in unfinished batches; {sum(1 for r in res if r['batch_id'] not in NOT_PASS and r.get('value') is None)} failed attempts")
    print(f"spent: ${spent_so_far(False):.2f} from reported usage; ${spent_so_far(True):.2f} if every uncached input "
          f"token was also billed as a cache write (budget ${BUDGET_USD:.2f})")
    bat = [r for r in ok if r.get("batch", True)] or ok
    if bat:
        c = [cost(r["usage"], batch=True) for r in bat]
        tin = sum(r["usage"]["input_tokens"] for r in bat) / len(bat)
        tout = sum(r["usage"]["output_tokens"] for r in bat) / len(bat)
        print(f"per call (batch prices): ${sum(c) / len(c):.5f}, {tin:.0f} input / {tout:.0f} output tokens; "
              f"full pass of {n}: about ${sum(c) / len(c) * n:.2f}")


def cmd_retry(a):
    ids = w2.read_ids(w2.P_UNITS)
    todo = todo_list(ids)
    print(f"{len(todo)} requests missing")
    T = w2.texts()
    s = _session()
    rows = []
    for p, u in todo:
        r = http(s, "POST", ENDPOINT, json=body(p, T[u], max_tokens=a.max_tokens))
        v, e, m, us = parse(r.json())
        if not model_ok(m):
            v, e = None, f"model mismatch: {m}"
        rows.append({"custom_id": cid(p["name"], u), "predicate": p["name"], "unit_id": u,
                     "batch_id": f"direct-max{a.max_tokens}", "value": v, "error": e, "model": m, "usage": us,
                     "batch": False, "endpoint": ENDPOINT})
        print(f"{rows[-1]['custom_id']}: value={v} err={e} usage={us}")
    w2.jl_append(P_RESULTS, rows)


def _claude_best():
    best = {}
    for r in w2.jl_read(w2.P_RESULTS):
        if r.get("value") is not None:
            best[(r["role"], r["predicate"], r["unit_id"])] = r
    return best


def cmd_export(a):
    ids = w2.read_ids(w2.P_UNITS)
    gpt = {}
    for r in w2.jl_read(P_RESULTS):
        if r.get("value") is not None and r["batch_id"] not in NOT_PASS:
            gpt[(r["predicate"], r["unit_id"])] = r
    cl = _claude_best()
    lacking = [u for u in ids if any((p["name"], u) not in gpt for p in w2.PROMPTS["predicates"])]
    if lacking and not a.drop_missing:
        raise SystemExit(f"{len(lacking)} units lack a {MODEL} answer; finish submit/collect/retry, or use "
                         f"--drop-missing (amendment rule: units still unanswered after the retries leave both universes)")
    if lacking:
        print(f"dropping {len(lacking)} units with no {MODEL} answer after the retries: {lacking}")
        ids = [u for u in ids if u not in set(lacking)]
    gpt_cost = sum(cost(r["usage"], batch=r.get("batch", True)) for r in gpt.values()) / len(gpt)
    haiku = [r for k, r in cl.items() if k[0] == "proxy"]
    opus = [r for k, r in cl.items() if k[0] == "oracle"]
    haiku_cost = sum(w2.cost(r["model"], r["usage"]) for r in haiku) / len(haiku)
    opus_cost = sum(w2.cost(r["model"], r["usage"]) for r in opus) / len(opus)
    for name, oracle_col, stage_cost, with_o2 in (
            ("all_gpt", "opus", round(haiku_cost / opus_cost, 6), True),      # plans on Opus, scored on GPT (H9 a)
            ("all_gptref", "gpt", round(haiku_cost / gpt_cost, 6), False)):   # GPT as the oracle throughout (H9 b)
        out = os.path.join(w2.WL, name)
        os.makedirs(out, exist_ok=True)
        preds = []
        for p in w2.PROMPTS["predicates"]:
            with open(os.path.join(out, f"{p['name']}.csv"), "w", newline="", encoding="utf8") as f:
                wr = csv.writer(f)
                wr.writerow(["unit_id", "oracle", "proxy_haiku"] + (["oracle2"] if with_o2 else []))
                for u in ids:
                    o = cl[("oracle", p["name"], u)]["value"] if oracle_col == "opus" else gpt[(p["name"], u)]["value"]
                    row = [u, o, cl[("proxy", p["name"], u)]["value"]]
                    if with_o2:
                        row.append(gpt[(p["name"], u)]["value"])
                    wr.writerow(row)
            preds.append({"name": p["name"], "file": f"{p['name']}.csv", "oracle_column": "oracle",
                          "score_columns": ["proxy_haiku"], "stage_costs": [stage_cost], "oracle_cost": 1.0,
                          "oracle2_column": "oracle2" if with_o2 else None})
        with open(os.path.join(out, "units.csv"), "w", newline="", encoding="utf8") as f:
            wr = csv.writer(f)
            wr.writerow(["unit_id"])
            wr.writerows([[u] for u in ids])
        spec = {"name": f"W2 CGA-WIKI two filters ({name})", "units": "units.csv",
                "notes": {"dataset": "Conversations Gone Awry, Wikipedia version (ConvoKit), Zhang et al. 2018",
                          "license": "Wikipedia talk-page text, CC BY-SA 4.0; this file holds IDs and model outputs only",
                          "oracle_model": w2.MODELS["oracle"] if oracle_col == "opus" else MODEL,
                          "proxy_model": w2.MODELS["proxy"],
                          "oracle2": f"{MODEL} (second oracle family)" if with_o2 else None,
                          "mean_cost_per_call_usd": {"haiku": haiku_cost, "opus": opus_cost, MODEL: gpt_cost},
                          "dropped_units_without_answer": lacking,
                          "costs": "oracle = 1; proxy stage cost = measured mean $ per call ratio",
                          "date": time.strftime("%Y-%m-%d")},
                "predicates": preds}
        json.dump(spec, open(os.path.join(out, "spec.json"), "w", encoding="utf8"), indent=2)
        print(f"wrote {os.path.relpath(out, ROOT).replace(os.sep, '/')} (stage cost {stage_cost})")


def cmd_wait(a):
    """Collect every --every seconds until no batch is unfinished (or --hours pass); then print the status.
    With --auto, send the next batch whenever none is in flight, until nothing is left to send by batch or the
    budget guard stops it."""
    t_end = time.time() + a.hours * 3600
    a.set = "all"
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
    s = sub.add_parser("smoke"); s.add_argument("--endpoint", default=ENDPOINT)
    s.add_argument("--units", type=int, default=10, help="pilot units to call, both questions each")
    s = sub.add_parser("costpilot"); s.add_argument("--models", default=",".join(PILOT_MODELS))
    s.add_argument("--units", type=int, default=10, help="pilot units per model, both questions each")
    s = sub.add_parser("submit"); s.add_argument("--set", choices=["pilot", "all"], default="all")
    s.add_argument("--max-batches", dest="max_batches", type=int, default=1,
                   help="chunks of 2,000 to send now (default 1: check the real cost before sending the rest)")
    sub.add_parser("collect")
    s = sub.add_parser("wait"); s.add_argument("--every", type=int, default=300, help="seconds between checks")
    s.add_argument("--hours", type=float, default=25.0)
    s.add_argument("--auto", action="store_true", help="send the next batch whenever none is in flight")
    sub.add_parser("status")
    s = sub.add_parser("retry"); s.add_argument("--max-tokens", dest="max_tokens", type=int, default=16000)
    s = sub.add_parser("export")
    s.add_argument("--drop-missing", dest="drop_missing", action="store_true",
                   help="leave out units that still have no answer after the retries (reported)")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()

"""W2 with gpt-5-nano as the proxy in two arms, reasoning effort low and minimal (H12);
amendments/2026-11-29_weak_proxy.md. Opus stays the oracle.

    python scripts/run_w2_nano_proxy.py selftest                  # offline: request bodies, parsing, costs
    python scripts/run_w2_nano_proxy.py seal                      # record the amendment's SHA-256 under data/
    python scripts/run_w2_nano_proxy.py --effort minimal smoke    # 5 direct calls (minimal arm only)
    python scripts/run_w2_nano_proxy.py quote                     # measured and projected dollars, both arms
    python scripts/run_w2_nano_proxy.py --effort low submit       # one Batch of the arm's missing requests
    python scripts/run_w2_nano_proxy.py wait                      # collect both arms; send what is still missing
    python scripts/run_w2_nano_proxy.py status                    # both arms
    python scripts/run_w2_nano_proxy.py --effort low retry        # still-missing requests as direct calls
    python scripts/run_w2_nano_proxy.py --effort low export       # workloads/W2/all_nano_low (and all_nano_min)

Request bodies and answer parsing come from the H11 runner (run_w2_openai_proxy.py), which is not changed: only the
model and the reasoning effort differ. Every command that calls the API first checks that the amendment is committed,
unchanged since that commit and equal to the recorded SHA-256. Cap: $5 for the study, both arms together. The key is
read from api_keys.txt and never printed; requests and results stay in data/ (git-ignored); smoke answers are recorded
but never printed, read or used.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import run_w2_wiki as w2            # noqa: E402  (units, texts, prompts)
import run_w2_openai as h9          # noqa: E402  (http, session, cost; its prices get gpt-5-nano from rp)
import run_w2_openai_proxy as rp    # noqa: E402  (H11: body, parse, ids, token estimate; left unchanged)

# ---------------------------------------------------------------- fixed by the amendment
MODEL = "gpt-5-nano"
ARMS = ("low", "minimal")                       # the reasoning effort of each arm
SHORT = {"low": "low", "minimal": "min"}        # folder suffixes
BUDGET_USD = 5.0                                # the whole study, both arms
OPUS_PER_CALL = rp.OPUS_PER_CALL                # Opus mean $ per W2 call, the oracle_cost unit
ENDPOINT = rp.ENDPOINT                          # Chat Completions; the smoke test may move to /v1/responses
MAX_OUTPUT_TOKENS = rp.MAX_OUTPUT_TOKENS        # 2000, as H11 and the Haiku proxy
MAX_BATCH_ATTEMPTS = rp.MAX_BATCH_ATTEMPTS      # 3 batches per request, then direct calls
SMOKE_CALLS = 5
CHUNK_TOKENS = 10_000_000                       # one batch per arm; halved if the provider's queue limit rejects it
NOT_PASS = {"smoke"}
TAG = "plancert W2 nano proxy"
AMEND_REL = "amendments/2026-11-29_weak_proxy.md"
AMEND = os.path.join(ROOT, *AMEND_REL.split("/"))


def run_dir(arm):
    return os.path.join(ROOT, "data", f"W2_nano_{SHORT[arm]}_run")


def wl_dir(arm):
    return os.path.join(w2.WL, f"all_nano_{SHORT[arm]}")


def p_results(arm):
    return os.path.join(run_dir(arm), "openai_proxy_results.jsonl")


def p_batches(arm):
    return os.path.join(run_dir(arm), "openai_proxy_batches.jsonl")


def scrub(text):
    """Error texts of the API may quote a masked key; never print or store even that."""
    return re.sub(r"sk-[A-Za-z0-9_\-\*]+", "sk-***", str(text))


# ---------------------------------------------------------------- the amendment guard
def amendment_sha():
    with open(AMEND, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True)


def committed_amendment():
    """'<commit> <committer date>' of the last commit of the amendment, if it is committed and unchanged since."""
    log = git("log", "-1", "--format=%H %cI", "--", AMEND_REL).stdout.strip()
    if not log:
        raise SystemExit(f"{AMEND_REL} is not committed yet: no API call before the commit (amendment rule)")
    if git("diff", "--quiet", "HEAD", "--", AMEND_REL).returncode != 0:
        raise SystemExit(f"{AMEND_REL} differs from the committed version: no API call")
    return log


def recorded_sha(arm):
    p = os.path.join(run_dir(arm), "amendment.sha256")
    if not os.path.exists(p):
        raise SystemExit(f"no recorded SHA-256 ({p}): run `seal` first")
    with open(p, encoding="utf8") as f:
        return f.read().split()[0]


def check_amendment():
    log = committed_amendment()
    h = amendment_sha()
    for arm in ARMS:
        if recorded_sha(arm) != h:
            raise SystemExit(f"the amendment changed since its SHA-256 was recorded for the {arm} arm: no API call")
    for arm in ARMS:
        p = os.path.join(run_dir(arm), "amendment_commit.txt")
        if not os.path.exists(p):
            with open(p, "w", encoding="utf8") as f:
                f.write(f"sha256 {h}\ncommit {log}\nchecked before the first call {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    return log


def cmd_seal(a):
    if not os.path.exists(AMEND):
        raise SystemExit(f"missing {AMEND_REL}")
    h = amendment_sha()
    for arm in ARMS:
        os.makedirs(run_dir(arm), exist_ok=True)
        p = os.path.join(run_dir(arm), "amendment.sha256")
        if os.path.exists(p) and recorded_sha(arm) != h and os.path.exists(p_results(arm)):
            raise SystemExit(f"{arm}: calls were made under another amendment text; not overwriting {p}")
        with open(p, "w", encoding="utf8") as f:
            f.write(f"{h}  {AMEND_REL}  sealed {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        print(f"{arm}: recorded sha256 {h} in {os.path.relpath(p, ROOT)}")


# ---------------------------------------------------------------- requests, answers, costs
def preds():
    return w2.PROMPTS["predicates"]


def body(arm, pred, text, endpoint=ENDPOINT, max_tokens=MAX_OUTPUT_TOKENS):
    """The H11 request with the model and the reasoning effort replaced."""
    b = rp.body(pred, text, MODEL, endpoint, max_tokens)
    if endpoint == "/v1/chat/completions":
        b["reasoning_effort"] = arm
    else:
        b["reasoning"] = {"effort": arm}
    return b


def model_ok(model):
    return rp.model_ok(model, MODEL)


def cost(r, conservative=False):
    return h9.cost(r["usage"], batch=r.get("batch", True), conservative=conservative, model=r.get("model"))


def batch_price(r, conservative=False):
    return h9.cost(r["usage"], batch=True, conservative=conservative, model=r.get("model"))


def rows(arm):
    return w2.jl_read(p_results(arm))


def spent(arm, conservative=False):
    return sum(cost(r, conservative) for r in rows(arm) if r.get("usage"))


def study_spent(conservative=False):
    return sum(spent(arm, conservative) for arm in ARMS)


def per_call_estimate(arm):
    """(conservative Batch $ per call, source): this arm's own calls; for the low arm before its first batch, H11's
    smoke calls of gpt-5-nano at low effort."""
    own = [batch_price(r, True) for r in rows(arm) if r.get("usage") and model_ok(r.get("model"))]
    if own:
        return sum(own) / len(own), f"{len(own)} calls of this arm"
    if arm == "low":
        h11 = [batch_price(r, True) for r in w2.jl_read(rp.P_RESULTS) if r.get("usage") and r.get("batch_id") == "smoke"
               and r.get("smoke_model") == MODEL and model_ok(r.get("model"))]
        if h11:
            return sum(h11) / len(h11), f"{len(h11)} H11 smoke calls of {MODEL} at low effort"
    raise SystemExit(f"no measured call for the {arm} arm yet: run its smoke test first")


# ---------------------------------------------------------------- bookkeeping
def done_and_pending(arm):
    done = {r["custom_id"] for r in rows(arm) if r.get("value") is not None and r["batch_id"] not in NOT_PASS}
    pending = set()
    for b in w2.jl_read(p_batches(arm)):
        if not b.get("collected"):
            pending.update(b["custom_ids"])
    return done, pending


def todo_list(arm, ids):
    done, pending = done_and_pending(arm)
    taken = done | pending
    return [(p, u) for u in ids for p in preds() if rp.cid(p["name"], u) not in taken]


def batch_todo(arm, ids):
    tries = {}
    for r in rows(arm):
        if r["batch_id"] not in NOT_PASS:
            tries[r["custom_id"]] = tries.get(r["custom_id"], 0) + 1
    return [(p, u) for p, u in todo_list(arm, ids) if tries.get(rp.cid(p["name"], u), 0) < MAX_BATCH_ATTEMPTS]


def in_flight_cost():
    total = 0.0
    for arm in ARMS:
        _, pending = done_and_pending(arm)
        if pending:
            total += len(pending) * per_call_estimate(arm)[0]
    return total


def rewrite_batches(arm, batches):
    tmp = p_batches(arm) + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        for b in batches:
            f.write(json.dumps(b) + "\n")
    os.replace(tmp, p_batches(arm))


def smoke_rows(arm):
    return [r for r in rows(arm) if r["batch_id"] == "smoke" and r["custom_id"] != "-"]


def smoke_passed(arm):
    s = smoke_rows(arm)
    return sum(r.get("value") is not None for r in s) >= SMOKE_CALLS and all(r.get("value") is not None for r in s)


def endpoint_of(arm):
    ok = [r for r in smoke_rows(arm) if r.get("value") is not None]
    return ok[-1]["endpoint"] if ok else ENDPOINT


# ---------------------------------------------------------------- commands
def cmd_selftest(a):
    T = w2.texts()
    u = w2.read_ids(w2.P_PILOT)[0]
    p = preds()[0]
    # the low arm's request is the H11 request with only the model replaced; minimal changes only the effort
    assert body("low", p, T[u]) == rp.body(p, T[u], MODEL)
    lo, mi = body("low", p, T[u]), body("minimal", p, T[u])
    assert mi.pop("reasoning_effort") == "minimal" and lo.pop("reasoning_effort") == "low" and mi == lo
    assert body("minimal", p, T[u], "/v1/responses")["reasoning"] == {"effort": "minimal"}
    assert lo["model"] == MODEL and lo["max_completion_tokens"] == 2000
    chat = {"model": MODEL + "-2025-08-07", "usage": {"prompt_tokens": 720, "completion_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 0}},
            "choices": [{"finish_reason": "stop", "message": {"content": '{"confidence_yes": 70}'}}]}
    v, e, m, us = rp.parse(chat, "/v1/chat/completions")
    assert v == 0.7 and e is None and model_ok(m) and us["output_tokens"] == 20, (v, e, m)
    assert rp.parse({"choices": [{"finish_reason": "length", "message": {"content": None}}]})[1] == "max_tokens"
    assert not model_ok("gpt-5-nano-mini") and not model_ok("gpt-6-luna")
    # price: 1M input and 1M output at Batch rates = (0.05 + 0.40) / 2
    r = {"usage": {"input_tokens": 1_000_000, "output_tokens": 1_000_000}, "model": MODEL, "batch": True}
    assert abs(cost(r) - 0.225) < 1e-12, cost(r)
    ids = w2.read_ids(w2.P_UNITS)
    n = len(ids) * len(preds())
    assert len({rp.cid(q["name"], x) for x in ids for q in preds()}) == n == 8352
    per_low, src = per_call_estimate("low")
    print(f"selftest ok: {MODEL}, arms {ARMS}, {n} requests per arm; low arm estimate ${per_low:.6f} per call "
          f"({src}), ${per_low * n:.2f} per arm; amendment sha256 {amendment_sha()}")


def cmd_smoke(a):
    if a.effort != "minimal":
        raise SystemExit("the amendment gives only the minimal arm a smoke test")
    arm = a.effort
    check_amendment()
    if smoke_passed(arm):
        print("smoke test already passed; not repeating it")
        return cmd_quote(a)
    T = w2.texts()
    units = w2.read_ids(w2.P_PILOT)[:SMOKE_CALLS]
    s = h9._session()
    done = smoke_rows(arm)
    if any(r.get("value") is None for r in done):
        raise SystemExit("the smoke test has failed (an unparsed answer): the arm is not run (amendment rule)")
    endpoint = endpoint_of(arm)                       # a run stopped by an account or service error resumes here
    for k, u in list(enumerate(units))[len(done):]:
        p = preds()[k % len(preds())]                 # the two predicates in turn
        try:
            r = h9.http(s, "POST", endpoint, json=body(arm, p, T[u], endpoint))
        except SystemExit as e:
            msg = scrub(e)
            if k or endpoint != "/v1/chat/completions" or not msg.startswith("HTTP 400"):
                w2.jl_append(p_results(arm), [{"custom_id": "-", "batch_id": "smoke", "value": None,
                                               "error": f"stopped: {msg[:400]}", "endpoint": endpoint}])
                raise SystemExit(f"smoke stopped after {k} calls: {msg[:400]}")
            print(f"rejected on {endpoint}: {msg[:400]}; trying /v1/responses", flush=True)
            endpoint = "/v1/responses"
            try:
                r = h9.http(s, "POST", endpoint, json=body(arm, p, T[u], endpoint))
            except SystemExit as e2:
                w2.jl_append(p_results(arm), [{"custom_id": "-", "batch_id": "smoke", "value": None,
                                               "error": f"stopped: {scrub(e2)[:400]}", "endpoint": endpoint}])
                raise SystemExit(f"smoke: both endpoints rejected the request: {scrub(e2)[:400]}")
        v, err, m, us = rp.parse(r.json(), endpoint)
        if not model_ok(m):
            v, err = None, f"model mismatch: {m}"
        w2.jl_append(p_results(arm), [{"custom_id": rp.cid(p["name"], u), "predicate": p["name"], "unit_id": u,
                                       "batch_id": "smoke", "value": v, "error": scrub(err) if err else err,
                                       "model": m, "usage": us, "batch": False, "endpoint": endpoint,
                                       "time": time.strftime("%Y-%m-%dT%H:%M:%S")}])
        print(f"smoke call {k + 1}: parsed={v is not None} err={scrub(err) if err else None} model={m} usage={us}",
              flush=True)
    print(f"smoke test: {'PASSED' if smoke_passed(arm) else 'FAILED'} ({endpoint})")
    cmd_quote(a)


def cmd_quote(a):
    n = len(w2.read_ids(w2.P_UNITS)) * len(preds())
    for arm in ARMS:
        measured = [r for r in rows(arm) if r.get("usage") and model_ok(r.get("model"))]
        if measured:
            k = len(measured)
            mean = {f: sum(r["usage"].get(f, 0) for r in measured) / k
                    for f in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")}
            print(f"{arm}: {k} calls measured ({', '.join(sorted({r['model'] for r in measured}))}): in "
                  f"{mean['input_tokens']:.0f} (cached {mean['cached_tokens']:.0f}), out {mean['output_tokens']:.1f} "
                  f"(reasoning {mean['reasoning_tokens']:.1f}); ${sum(map(batch_price, measured)) / k:.6f} per call "
                  f"at Batch prices")
        try:
            per, src = per_call_estimate(arm)
        except SystemExit as e:
            print(f"{arm}: {e}")
            continue
        print(f"{arm}: projected full arm ${per * n:.2f} (conservative, from {src})")
    print(f"spent ${study_spent():.4f} (conservative ${study_spent(True):.4f}), both arms; cap ${BUDGET_USD:.2f}")


def submit(arm, chunk_tokens=CHUNK_TOKENS):
    """Send one batch of the arm's missing requests (its batch attempts permitting). True if one was sent."""
    check_amendment()
    ids = w2.read_ids(w2.P_UNITS)
    _, pending = done_and_pending(arm)
    if pending:
        print(f"{arm}: a batch is still in flight ({len(pending)} requests)")
        return False
    todo = batch_todo(arm, ids)
    if not todo:
        print(f"{arm}: nothing to submit by batch")
        return False
    if arm == "minimal" and not smoke_passed(arm):
        raise SystemExit("minimal arm: its smoke test has not passed (amendment rule)")
    per_call, src = per_call_estimate(arm)
    projected = study_spent(True) + in_flight_cost() + per_call * len(todo)
    tok = rp.est_tokens()
    chunk, total = [], 0
    for p, u in todo:
        t = tok(p, u)
        if chunk and total + t > chunk_tokens:
            break
        chunk.append((p, u))
        total += t
    print(f"{arm}: budget guard: ${per_call:.6f} per call ({src}); spent ${study_spent(True):.4f}; in flight "
          f"${in_flight_cost():.2f}; {len(todo)} left; projected ${projected:.2f} of ${BUDGET_USD:.2f}; this batch "
          f"{len(chunk)} requests, ~{total:,} input tokens", flush=True)
    if projected > BUDGET_USD:
        raise SystemExit("stopped: the projection exceeds the cap (amendment rule); nothing was sent")
    T = w2.texts()
    s = h9._session()
    reqdir = os.path.join(run_dir(arm), "openai_proxy_requests")
    os.makedirs(reqdir, exist_ok=True)
    path = os.path.join(reqdir, time.strftime("%Y%m%dT%H%M%S") + ".jsonl")
    endpoint = endpoint_of(arm)
    with open(path, "w", encoding="utf8") as f:
        for p, u in chunk:
            f.write(json.dumps({"custom_id": rp.cid(p["name"], u), "method": "POST", "url": endpoint,
                                "body": body(arm, p, T[u], endpoint)}) + "\n")
    with open(path, "rb") as fh:
        up = h9.http(s, "POST", "/v1/files", data={"purpose": "batch"},
                     files={"file": (os.path.basename(path), fh, "application/jsonl")}).json()
    bt = h9.http(s, "POST", "/v1/batches", json={"input_file_id": up["id"], "endpoint": endpoint,
                                                 "completion_window": "24h",
                                                 "metadata": {"study": TAG, "arm": arm}}).json()
    w2.jl_append(p_batches(arm), [{"batch_id": bt["id"], "input_file_id": up["id"], "endpoint": endpoint,
                                   "model": MODEL, "reasoning_effort": arm,
                                   "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   "created_at_api": bt.get("created_at"),
                                   "custom_ids": [rp.cid(p["name"], u) for p, u in chunk], "collected": False}])
    print(f"{arm}: submitted {len(chunk)} requests as {bt['id']} ({bt.get('status')})", flush=True)
    return True


def _rows_from_file(s, file_id, batch_id, endpoint):
    out = []
    for line in h9.http(s, "GET", f"/v1/files/{file_id}/content").text.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        pred, unit = rp.split_cid(d["custom_id"])
        row = {"custom_id": d["custom_id"], "predicate": pred, "unit_id": unit, "batch_id": batch_id,
               "value": None, "batch": True, "endpoint": endpoint}
        resp = d.get("response") or {}
        if d.get("error") or resp.get("status_code", 200) != 200:
            err = d.get("error") or (resp.get("body") or {}).get("error") or {}
            row["error"] = scrub(f"errored: {err.get('code', '')} {err.get('message', '')}".strip())
        else:
            v, e, m, us = rp.parse(resp["body"], endpoint)
            if not model_ok(m):
                v, e = None, f"model mismatch: {m}"
            row.update(value=v, error=e, model=m, usage=us)
        out.append(row)
    return out


def collect(arm):
    batches = w2.jl_read(p_batches(arm))
    if all(b.get("collected") for b in batches):
        return
    check_amendment()
    s = h9._session()
    have = {r["batch_id"] for r in rows(arm)}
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
            print(f"{time.strftime('%H:%M:%S')} {arm} {b['batch_id']}: {st} ({rc.get('completed', 0)} done, "
                  f"{rc.get('failed', 0)} failed of {rc.get('total', '?')})", flush=True)
            continue
        out = []
        for fid in (info.get("output_file_id"), info.get("error_file_id")):
            if fid:
                out += _rows_from_file(s, fid, b["batch_id"], b.get("endpoint", ENDPOINT))
        if st == "failed":
            errs = (info.get("errors") or {}).get("data") or []
            b["failure"] = scrub("; ".join(f"{e.get('code')}: {e.get('message')}" for e in errs))[:500]
            print(f"{arm} {b['batch_id']}: failed ({b['failure']})", flush=True)
        w2.jl_append(p_results(arm), out)
        b.update(collected=True, final_status=st, collected_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                 completed_at_api=info.get("completed_at"))
        changed = True
        bad = {}
        for r in out:
            if r["value"] is None:
                bad[r["error"]] = bad.get(r["error"], 0) + 1
        print(f"{time.strftime('%H:%M:%S')} {arm} {b['batch_id']}: {st}, collected "
              f"{sum(r['value'] is not None for r in out)}/{len(b['custom_ids'])}"
              + (f"; failed {bad}" if bad else ""), flush=True)
    if changed:
        rewrite_batches(arm, batches)


def cmd_submit(a):
    submit(a.effort, a.chunk_tokens)


def cmd_collect(a):
    for arm in ARMS:
        collect(arm)


def cmd_wait(a):
    """Collect both arms; when an arm has no batch in flight and requests are missing, send its next batch (smaller
    if the provider's queue limit rejected the last one). Ends when nothing is in flight or can be sent."""
    arms = [a.effort] if a.effort else list(ARMS)
    chunk = {arm: a.chunk_tokens for arm in arms}
    stopped, rejected = {}, {arm: 0 for arm in arms}
    t_end = time.time() + a.hours * 3600
    while True:
        busy = False
        for arm in arms:
            try:
                collect(arm)
                if done_and_pending(arm)[1]:
                    busy = True
                    continue
                if arm in stopped:
                    continue
                batches = w2.jl_read(p_batches(arm))
                if not batches:                          # never submitted here: nothing to continue
                    continue
                last = batches[-1]
                if last.get("final_status") == "failed" and batch_todo(arm, w2.read_ids(w2.P_UNITS)):
                    if "token" not in last.get("failure", "").lower() or rejected[arm] >= 20:
                        stopped[arm] = last.get("failure", "")
                        print(f"{arm}: batch failed, not resending automatically: {stopped[arm]}", flush=True)
                        continue
                    rejected[arm] += 1
                    chunk[arm] = max(200_000, min(chunk[arm], len(last["custom_ids"]) * 750) // 2)
                    print(f"{arm}: queue limit; next batch at most ~{chunk[arm]:,} input tokens", flush=True)
                if submit(arm, chunk[arm]):
                    busy = True
            except SystemExit as e:
                stopped[arm] = scrub(e)
                print(f"{arm}: {stopped[arm]}", flush=True)
        if not busy:
            break
        if time.time() > t_end:
            print("stopped waiting: batches still unfinished")
            break
        time.sleep(a.every)
    cmd_status(a)


def cmd_status(a):
    n = len(w2.read_ids(w2.P_UNITS)) * len(preds())
    for arm in ARMS:
        res = rows(arm)
        done, pending = done_and_pending(arm)
        failed = sum(1 for r in res if r["batch_id"] not in NOT_PASS and r.get("value") is None)
        print(f"{arm}: {len(done)} of {n} scored; {len(pending)} in unfinished batches; {failed} failed attempts; "
              f"spent ${spent(arm):.4f} (conservative ${spent(arm, True):.4f})")
        ok = [r for r in res if r.get("value") is not None and r["batch_id"] not in NOT_PASS]
        if ok:
            c = sum(map(cost, ok)) / len(ok)
            tok = {f: sum(r["usage"].get(f, 0) for r in ok) / len(ok)
                   for f in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")}
            print(f"    per call ${c:.7f} as billed, stage cost {c / OPUS_PER_CALL:.4f}; mean tokens in "
                  f"{tok['input_tokens']:.0f} (cached {tok['cached_tokens']:.0f}), out {tok['output_tokens']:.1f} "
                  f"(reasoning {tok['reasoning_tokens']:.1f}); model {', '.join(sorted({r['model'] for r in ok}))}")
    print(f"study total ${study_spent():.4f} (conservative ${study_spent(True):.4f}), smoke included; "
          f"cap ${BUDGET_USD:.2f}")


def cmd_retry(a):
    arm = a.effort
    check_amendment()
    todo = todo_list(arm, w2.read_ids(w2.P_UNITS))
    print(f"{arm}: {len(todo)} requests missing")
    if not todo:
        return
    T = w2.texts()
    s = h9._session()
    endpoint = endpoint_of(arm)
    per_call = per_call_estimate(arm)[0] * 2          # direct calls are billed at standard prices
    for k, (p, u) in enumerate(todo):
        if study_spent(True) + in_flight_cost() + per_call * (len(todo) - k) > BUDGET_USD:
            raise SystemExit("stopped: cap reached")
        r = h9.http(s, "POST", endpoint, json=body(arm, p, T[u], endpoint, a.max_tokens))
        v, e, m, us = rp.parse(r.json(), endpoint)
        if not model_ok(m):
            v, e = None, f"model mismatch: {m}"
        w2.jl_append(p_results(arm), [{"custom_id": rp.cid(p["name"], u), "predicate": p["name"], "unit_id": u,
                                       "batch_id": f"direct-max{a.max_tokens}", "value": v,
                                       "error": scrub(e) if e else e, "model": m, "usage": us, "batch": False,
                                       "endpoint": endpoint}])
        print(f"{rp.cid(p['name'], u)}: parsed={v is not None} err={scrub(e) if e else None}", flush=True)


def cmd_export(a):
    arm = a.effort
    ids = w2.read_ids(w2.P_UNITS)
    got = {}
    for r in rows(arm):
        if r.get("value") is not None and r["batch_id"] not in NOT_PASS and model_ok(r.get("model")):
            got[(r["predicate"], r["unit_id"])] = r
    with open(os.path.join(w2.WL, "all", "spec.json"), encoding="utf8") as f:
        base = json.load(f)
    opus = {}
    for p in base["predicates"]:
        with open(os.path.join(w2.WL, "all", p["file"]), encoding="utf8") as f:
            for row in csv.DictReader(f):
                opus[(p["name"], row["unit_id"])] = row["oracle"]
    lacking = [u for u in ids if any((p["name"], u) not in got or (p["name"], u) not in opus for p in preds())]
    if lacking and not a.drop_missing:
        raise SystemExit(f"{arm}: {len(lacking)} units lack a score; finish the pass or use --drop-missing")
    ids = [u for u in ids if u not in set(lacking)]
    per_call = sum(map(cost, got.values())) / len(got)
    stage = round(per_call / OPUS_PER_CALL, 6)
    out = wl_dir(arm)
    os.makedirs(out, exist_ok=True)
    spec_preds = []
    for p in preds():
        with open(os.path.join(out, f"{p['name']}.csv"), "w", newline="", encoding="utf8") as f:
            wr = csv.writer(f)
            wr.writerow(["unit_id", "oracle", "proxy_nano"])
            for u in ids:
                wr.writerow([u, opus[(p["name"], u)], got[(p["name"], u)]["value"]])
        spec_preds.append({"name": p["name"], "file": f"{p['name']}.csv", "oracle_column": "oracle",
                           "score_columns": ["proxy_nano"], "stage_costs": [stage], "oracle_cost": 1.0,
                           "oracle2_column": None})
    with open(os.path.join(out, "units.csv"), "w", newline="", encoding="utf8") as f:
        wr = csv.writer(f)
        wr.writerow(["unit_id"])
        wr.writerows([[u] for u in ids])
    ok = [r for r in got.values() if r.get("usage")]
    spec = {"name": f"W2 CGA-WIKI two filters (all_nano_{SHORT[arm]})", "units": "units.csv",
            "notes": {"dataset": base["notes"]["dataset"], "license": base["notes"]["license"],
                      "oracle_model": base["notes"]["oracle_model"], "proxy_model": MODEL,
                      "reasoning_effort": arm, "model_reported": sorted({r["model"] for r in ok}),
                      "amendment": AMEND_REL,
                      "mean_cost_per_call_usd": {MODEL: per_call, "opus": OPUS_PER_CALL},
                      "mean_tokens_per_call": {f: sum(r["usage"].get(f, 0) for r in ok) / len(ok)
                                               for f in ("input_tokens", "output_tokens", "reasoning_tokens")},
                      "dropped_units_without_score": lacking,
                      "costs": "oracle = 1; proxy stage cost = measured mean $ per call / Opus $0.00299",
                      "date": time.strftime("%Y-%m-%d")},
            "predicates": spec_preds}
    with open(os.path.join(out, "spec.json"), "w", encoding="utf8") as f:
        json.dump(spec, f, indent=2)
    print(f"wrote {os.path.relpath(out, ROOT).replace(os.sep, '/')}: {len(ids)} units, stage cost {stage} (${per_call:.7f} per call); dropped {len(lacking)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--effort", choices=ARMS, default=None, help="the arm (required by smoke, submit, retry, export)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("selftest", "seal", "smoke", "quote", "collect", "status"):
        sub.add_parser(name)
    s = sub.add_parser("submit"); s.add_argument("--chunk-tokens", dest="chunk_tokens", type=int, default=CHUNK_TOKENS)
    s = sub.add_parser("wait"); s.add_argument("--every", type=int, default=180)
    s.add_argument("--hours", type=float, default=25.0)
    s.add_argument("--chunk-tokens", dest="chunk_tokens", type=int, default=CHUNK_TOKENS)
    s = sub.add_parser("retry"); s.add_argument("--max-tokens", dest="max_tokens", type=int, default=16000)
    s = sub.add_parser("export"); s.add_argument("--drop-missing", dest="drop_missing", action="store_true")
    a = ap.parse_args()
    if a.cmd in ("smoke", "submit", "retry", "export") and not a.effort:
        ap.error(f"{a.cmd} needs --effort {'|'.join(ARMS)}")
    try:
        globals()[f"cmd_{a.cmd}"](a)
    except SystemExit as e:
        raise SystemExit(scrub(e)) if isinstance(e.code, str) else e


if __name__ == "__main__":
    main()

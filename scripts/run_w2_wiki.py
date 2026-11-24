"""W2 real-model runner: two filters over CGA-WIKI with Claude (resumable).

    python scripts/run_w2_wiki.py prepare              # corpus -> units, texts, pilot subset
    python scripts/run_w2_wiki.py smoke                # 2 live calls per model, to check keys and prompts
    python scripts/run_w2_wiki.py submit --role oracle --set pilot   # or --role proxy, --set all
    python scripts/run_w2_wiki.py collect              # download finished batches (run again until done)
    python scripts/run_w2_wiki.py status               # progress and dollars spent per key
    python scripts/run_w2_wiki.py export               # CSVs + spec.json for scripts/build_universe.py

Every step is safe to re-run. Results are appended to data/W2_run/results.jsonl the moment they are
downloaded, and `submit` sends only (role, predicate, unit) triples that have no result and are not
waiting in an unfinished batch. If a key runs out of credit, the key pool moves to the next key in
api_keys.txt; requests that failed are simply sent again by the next `submit`.

Data: the conversation text is CC BY-SA 4.0 Wikipedia talk-page text (via ConvoKit) and stays in data/
(git-ignored). Speaker names are never sent to the model. Only IDs, labels and scores are exported.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from plancert.keypool import KeyPool  # noqa: E402

WL = os.path.join(ROOT, "workloads", "W2")
RUN = os.path.join(ROOT, "data", "W2_run")
RAW = os.path.join(ROOT, "data", "raw")
PROMPTS = json.load(open(os.path.join(WL, "prompts.json"), encoding="utf8"))
MODELS = {"oracle": PROMPTS["oracle_model"], "proxy": PROMPTS["proxy_model"]}
# $ per 1M tokens (input, output), standard API rates; batches are billed at half.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}
BATCH_DISCOUNT = 0.5
MAX_PER_BATCH = 5000
SCHEMAS = {
    "oracle": {"type": "object", "properties": {"answer": {"type": "boolean"}},
               "required": ["answer"], "additionalProperties": False},
    "proxy": {"type": "object", "properties": {"confidence_yes": {"type": "integer"}},
              "required": ["confidence_yes"], "additionalProperties": False},
}
P_TEXTS, P_UNITS, P_PILOT = (os.path.join(RUN, f) for f in ("texts.jsonl", "units.csv", "pilot.csv"))
P_RESULTS, P_BATCHES = os.path.join(RUN, "results.jsonl"), os.path.join(RUN, "batches.jsonl")


# ---------------------------------------------------------------- small helpers
def jl_read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def jl_append(path, rows):
    with open(path, "a", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_ids(path):
    with open(path, newline="", encoding="utf8") as f:
        return [r["unit_id"] for r in csv.DictReader(f)]


_UNIT_INDEX = None


def unit_index():
    """Position of each unit in units.csv. Conversation IDs contain dots, which custom_id does not allow."""
    global _UNIT_INDEX
    if _UNIT_INDEX is None:
        _UNIT_INDEX = {u: i for i, u in enumerate(read_ids(P_UNITS))}
    return _UNIT_INDEX


ROLE_OF = {r[0]: r for r in ("oracle", "proxy")}
PRED_NAMES = [p["name"] for p in PROMPTS["predicates"]]


def cid(role, pred, unit):
    # custom_id allows [A-Za-z0-9_-], max 64 chars: e.g. "o0-1234" = oracle, predicate 0, unit 1234
    return f"{role[0]}{PRED_NAMES.index(pred)}-{unit_index()[unit]}"


def split_cid(custom_id):
    head, idx = custom_id.split("-")
    return ROLE_OF[head[0]], PRED_NAMES[int(head[1:])], _UNITS()[int(idx)]


def _UNITS():
    return list(unit_index())


def texts():
    return {r["unit_id"]: r["text"] for r in jl_read(P_TEXTS)}


def request_params(role, pred, text):
    instr = PROMPTS["oracle_instruction" if role == "oracle" else "proxy_instruction"]
    user = f"Conversation:\n<conversation>\n{text}\n</conversation>\n\nQuestion: {pred['question']}\n\n{instr}"
    return dict(model=MODELS[role], max_tokens=4000 if role == "oracle" else 2000,
                system=PROMPTS["system"], messages=[{"role": "user", "content": user}],
                output_config={"effort": "low",
                               "format": {"type": "json_schema", "schema": SCHEMAS[role]}})


def parse(role, msg):
    """Return (value, error). value is 0/1 for the oracle and a score in [0, 1] for the proxy."""
    if msg.stop_reason == "refusal":
        return None, "refusal"
    if msg.stop_reason == "max_tokens":
        return None, "max_tokens"
    text = next((b.text for b in msg.content if b.type == "text"), None)
    if text is None:
        return None, "no text block"
    try:
        d = json.loads(text)
        if role == "oracle":
            return int(bool(d["answer"])), None
        return min(100, max(0, int(d["confidence_yes"]))) / 100.0, None
    except (ValueError, KeyError, TypeError) as e:
        return None, f"parse error: {e}"


def cost(model, usage, batch=True):
    pin, pout = PRICES.get(model, (0.0, 0.0))
    d = (usage.get("input_tokens", 0) * pin + usage.get("output_tokens", 0) * pout) / 1e6
    return d * (BATCH_DISCOUNT if batch else 1.0)


def usage_dict(u):
    return {"input_tokens": getattr(u, "input_tokens", 0) or 0,
            "output_tokens": getattr(u, "output_tokens", 0) or 0}


# ---------------------------------------------------------------- commands
def cmd_prepare(a):
    from convokit import Corpus, download
    os.makedirs(RUN, exist_ok=True)
    path = download("conversations-gone-awry-corpus", data_dir=RAW)
    corpus = Corpus(filename=path)
    rows, dropped = [], 0
    for conv in sorted(corpus.iter_conversations(), key=lambda c: c.id):
        utts = sorted((u for u in conv.iter_utterances() if not u.meta.get("is_section_header")),
                      key=lambda u: (u.timestamp or 0, u.id))
        # Number the speakers instead of sending account names.
        names = {}
        lines = []
        for u in utts:
            sp = names.setdefault(u.speaker.id, f"Editor {chr(65 + len(names)) if len(names) < 26 else len(names)}")
            lines.append(f"{sp}: {u.text.strip()}")
        text = "\n\n".join(lines)
        if len(text) > PROMPTS["max_chars"]:
            dropped += 1
            continue
        rows.append({"unit_id": conv.id, "text": text,
                     "human_attack": int(bool(conv.meta.get("conversation_has_personal_attack")))})
    with open(P_TEXTS, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for p, ids in ((P_UNITS, [r["unit_id"] for r in rows]),
                   (P_PILOT, sorted(random.Random(20261124).sample([r["unit_id"] for r in rows], a.pilot)))):
        with open(p, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["unit_id"])
            w.writerows([[i] for i in ids])
    os.makedirs(WL, exist_ok=True)
    with open(os.path.join(WL, "units.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["unit_id"])
        w.writerows([[r["unit_id"]] for r in rows])
    chars = sorted(len(r["text"]) for r in rows)
    print(f"N={len(rows)} conversations kept, {dropped} dropped as longer than {PROMPTS['max_chars']} chars; "
          f"pilot={a.pilot}; median {chars[len(chars) // 2]} chars")


def done_and_pending():
    done = {r["custom_id"] for r in jl_read(P_RESULTS) if r.get("value") is not None}
    pending = set()
    for b in jl_read(P_BATCHES):
        if not b.get("collected"):
            pending.update(b["custom_ids"])
    return done, pending


def cmd_submit(a):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    ids = read_ids(P_PILOT if a.set == "pilot" else P_UNITS)
    T = texts()
    done, pending = done_and_pending()
    todo = [(p, u) for p in PROMPTS["predicates"] for u in ids
            if cid(a.role, p["name"], u) not in done | pending]
    if not todo:
        print("nothing to submit: every request has a result or is in a running batch")
        return
    pool = KeyPool()
    for s in range(0, len(todo), MAX_PER_BATCH):
        chunk = todo[s:s + MAX_PER_BATCH]
        reqs = [Request(custom_id=cid(a.role, p["name"], u),
                        params=MessageCreateParamsNonStreaming(**request_params(a.role, p, T[u])))
                for p, u in chunk]
        batch = pool.call(lambda c: c.messages.batches.create(requests=reqs))
        jl_append(P_BATCHES, [{"batch_id": batch.id, "key": pool.label, "role": a.role,
                               "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "custom_ids": [r["custom_id"] for r in reqs], "collected": False}])
        print(f"submitted {len(reqs)} {a.role} requests as {batch.id} on key '{pool.label}'")


def cmd_collect(a):
    pool = KeyPool()
    batches = jl_read(P_BATCHES)
    changed = False
    for b in batches:
        if b.get("collected"):
            continue
        client = pool.client_for(b["key"])
        info = client.messages.batches.retrieve(b["batch_id"])
        if info.processing_status != "ended":
            rc = info.request_counts
            print(f"{b['batch_id']}: {info.processing_status} ({rc.succeeded} done, {rc.processing} running)")
            continue
        out, failed = [], {}
        for res in client.messages.batches.results(b["batch_id"]):
            role, pred, unit = split_cid(res.custom_id)
            row = {"custom_id": res.custom_id, "role": role, "predicate": pred, "unit_id": unit,
                   "batch_id": b["batch_id"], "key": b["key"], "value": None}
            if res.result.type == "succeeded":
                msg = res.result.message
                val, err = parse(role, msg)
                if msg.model != MODELS[role]:
                    val, err = None, f"model mismatch: {msg.model}"
                row.update(value=val, error=err, model=msg.model, usage=usage_dict(msg.usage))
            else:
                err = res.result.type
                if res.result.type == "errored":
                    e = res.result.error
                    err = f"errored: {getattr(getattr(e, 'error', e), 'message', e)}"
                row.update(error=err)
            if row["value"] is None:
                failed[row["error"]] = failed.get(row["error"], 0) + 1
            out.append(row)
        jl_append(P_RESULTS, out)
        b["collected"] = True
        changed = True
        ok = sum(r["value"] is not None for r in out)
        print(f"{b['batch_id']}: collected {ok}/{len(out)} ok" + (f"; failed {failed} (re-run submit to resend)" if failed else ""))
        if any("credit" in k.lower() for k in failed):
            print("  some requests failed for lack of credit on this key: add credit or a key, then run submit again")
    if changed:  # rewrite the batch log with the collected flags
        tmp = P_BATCHES + ".tmp"
        with open(tmp, "w", encoding="utf8") as f:
            for b in batches:
                f.write(json.dumps(b) + "\n")
        os.replace(tmp, P_BATCHES)


def cmd_status(a):
    res = [r for r in jl_read(P_RESULTS)]
    ok = [r for r in res if r.get("value") is not None]
    done, pending = done_and_pending()
    n_units = len(read_ids(P_UNITS)) if os.path.exists(P_UNITS) else 0
    n_pred = len(PROMPTS["predicates"])
    for role in MODELS:
        k = sum(r["role"] == role for r in ok)
        print(f"{role:6s} {MODELS[role]}: {k} results of {n_units * n_pred} (all units)")
    print(f"waiting in unfinished batches: {len(pending)}; failed attempts so far: {len(res) - len(ok)}")
    spend = {}
    for r in res:
        if r.get("usage"):
            spend[r["key"]] = spend.get(r["key"], 0.0) + cost(r["model"], r["usage"])
    for k, v in spend.items():
        print(f"spent on key '{k}': ${v:.2f}")
    if ok:
        per = {}
        for r in ok:
            per.setdefault(r["role"], []).append(cost(r["model"], r["usage"]))
        for role, cs in per.items():
            avg = sum(cs) / len(cs)
            print(f"{role}: ${avg:.5f} per call; full run of {n_units * n_pred} calls: about ${avg * n_units * n_pred:.2f}")


def cmd_smoke(a):
    T = texts()
    u = read_ids(P_PILOT)[0]
    pool = KeyPool()
    for role in MODELS:
        for p in PROMPTS["predicates"]:
            msg = pool.call(lambda c: c.messages.create(**request_params(role, p, T[u])))
            val, err = parse(role, msg)
            print(f"[{pool.label}] {role} {p['name']} unit {u}: value={val} err={err} "
                  f"usage={usage_dict(msg.usage)} cost=${cost(msg.model, usage_dict(msg.usage), batch=False):.4f}")


def cmd_export(a):
    ids = read_ids(P_PILOT if a.set == "pilot" else P_UNITS)
    best = {}
    for r in jl_read(P_RESULTS):
        if r.get("value") is not None:
            best[(r["role"], r["predicate"], r["unit_id"])] = r
    out = os.path.join(WL, a.set)
    os.makedirs(out, exist_ok=True)
    preds, missing = [], 0
    oracle_cost = proxy_cost = None
    costs = {"oracle": [], "proxy": []}
    for r in best.values():
        costs[r["role"]].append(cost(r["model"], r["usage"]))
    if costs["oracle"] and costs["proxy"]:
        oracle_cost = sum(costs["oracle"]) / len(costs["oracle"])
        proxy_cost = sum(costs["proxy"]) / len(costs["proxy"])
    for p in PROMPTS["predicates"]:
        rows = []
        for u in ids:
            o, s = best.get(("oracle", p["name"], u)), best.get(("proxy", p["name"], u))
            if o is None or s is None:
                missing += 1
                continue
            rows.append([u, o["value"], s["value"]])
        with open(os.path.join(out, f"{p['name']}.csv"), "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["unit_id", "oracle", "proxy_haiku"])
            w.writerows(rows)
        preds.append({"name": p["name"], "file": f"{p['name']}.csv", "oracle_column": "oracle",
                      "score_columns": ["proxy_haiku"],
                      "stage_costs": [round(proxy_cost / oracle_cost, 6) if oracle_cost else 0.02],
                      "oracle_cost": 1.0, "oracle2_column": None})
    with open(os.path.join(out, "units.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["unit_id"])
        w.writerows([[u] for u in ids])
    spec = {"name": f"W2 CGA-WIKI two filters ({a.set})", "units": "units.csv",
            "notes": {"dataset": "Conversations Gone Awry, Wikipedia version (ConvoKit), Zhang et al. 2018",
                      "license": "Wikipedia talk-page text, CC BY-SA 4.0; this file holds IDs and model outputs only",
                      "oracle_model": MODELS["oracle"], "proxy_model": MODELS["proxy"],
                      "costs": "oracle = 1; proxy stage cost = measured mean $ per call ratio",
                      "date": time.strftime("%Y-%m-%d")},
            "predicates": preds}
    json.dump(spec, open(os.path.join(out, "spec.json"), "w", encoding="utf8"), indent=2)
    print(f"wrote {out}: {len(ids)} units, {missing} (predicate, unit) pairs still missing a result")
    if missing:
        print("  build_universe.py needs every unit; finish submit/collect first")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare"); s.add_argument("--pilot", type=int, default=300)
    sub.add_parser("smoke")
    s = sub.add_parser("submit"); s.add_argument("--role", choices=list(MODELS), required=True)
    s.add_argument("--set", choices=["pilot", "all"], default="pilot")
    sub.add_parser("collect")
    sub.add_parser("status")
    s = sub.add_parser("export"); s.add_argument("--set", choices=["pilot", "all"], default="pilot")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()

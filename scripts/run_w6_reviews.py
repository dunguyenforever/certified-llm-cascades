"""W6 real-model runner: W4's Reviews join on a new draw with more reviews per movie, two pair proxies (resumable).

W6 is the join of W4 (the Reviews task of FDJ and SemBench: a pair matches when both reviews are about the same movie
and give the same verdict) on a new draw from the same crawl: 4 movies x 75 reviews per side, W4's 10 movies
excluded, L = R = 300 reviews, N = 90,000 pairs, so a quarter of the pairs are same-movie pairs (W4: a tenth).
Every pair gets two proxy scores and one oracle label:
    proxy_emb    all-MiniLM-L6-v2 cosine of "Movie: title. Review: text", clipped to [0, 1] (local, free; as W4)
    proxy_haiku  claude-haiku-5-5 confidence 0-100, divided by 100, with W2's proxy instruction (Batch API)
    oracle       claude-opus-5-5 yes/no with W4's prompt (Batch API)
Hypothesis H13 is fixed in amendments/2026-11-29_W6.md before the full pass.

    python scripts/run_w6_reviews.py prepare           # Kaggle CSVs -> records, pairs, gold labels, pilot subset
    python scripts/run_w6_reviews.py embed             # MiniLM cosine per pair (local, free)
    python scripts/run_w6_reviews.py smoke             # 2 direct calls per model (answers neither stored nor printed)
    python scripts/run_w6_reviews.py run --set pilot   # submit + poll + collect the 1,000 pilot pairs, both models
    python scripts/run_w6_reviews.py pilot             # pilot statistics; data/W6_run/pilot_fit.npz for make_synthetic.py
    python scripts/run_w6_reviews.py seal              # record the amendment's SHA-256 (once X and Y are fixed)
    python scripts/run_w6_reviews.py run --set all     # the full pass; refused until the sealed amendment is committed
    python scripts/run_w6_reviews.py retry             # direct calls (up to 16,000 output tokens) after 3 failed tries
    python scripts/run_w6_reviews.py status            # progress, dollars, agreement with the gold labels
    python scripts/run_w6_reviews.py export            # workloads/W6/all: IDs, labels and scores only

Account: only the key labeled KEY in api_keys.txt is used (a filter on the key pool); no other key is ever tried.
Credit running out is safe: every result is appended (and fsynced) to data/W6_run/results.jsonl as soon as it is
downloaded, and every batch is logged in batches.jsonl before anything else happens. When the account has no credit
left, `run` stops with exit code 3 and keeps everything; once credit is added to the same account, `run --set all`
sends only the requests that are still missing. Before every submission the runner projects the total (spent so far
plus every request without a result, at the measured mean $ per call) and refuses to send above CAP_USD.

Data: Kaggle andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews (v4), the same CSVs as W4 in data/raw/rt/.
Texts stay in data/ (git-ignored); only IDs, labels and scores are exported. Nothing here prints a review or a key.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from plancert.keypool import KeyPool, NoKeysLeft  # noqa: E402
from run_w2_wiki import MAX_PER_BATCH, SCHEMAS, cost, jl_append, jl_read, parse, usage_dict  # noqa: E402
from run_w4_reviews import clean, is_credit_error, preflight, read_csv, record_block, write_csv  # noqa: E402

PROMPTS = json.load(open(os.path.join(ROOT, "workloads", "W6", "prompts.json"), encoding="utf8"))
# Overridable for dry runs on fake data; the defaults are the real locations.
WL = os.environ.get("W6_WL", os.path.join(ROOT, "workloads", "W6"))
RUN = os.environ.get("W6_RUN", os.path.join(ROOT, "data", "W6_run"))
RAW = os.environ.get("W6_RAW", os.path.join(ROOT, "data", "raw", "rt"))
AMEND_REL = "amendments/2026-11-29_W6.md"
AMEND = os.environ.get("W6_AMEND", os.path.join(ROOT, *AMEND_REL.split("/")))
KEY = "account1"          # chosen by the user on 2026-11-29: every W6 call runs on this account only
CAP_USD = 126.0           # hard cap approved on 2026-11-29 for the pilot and the full pass together
D = PROMPTS["design"]
PRED = PROMPTS["predicates"][0]
ROLES = ("proxy", "oracle")                 # submission order: the cheap Haiku requests first
MODELS = {"oracle": PROMPTS["oracle_model"], "proxy": PROMPTS["pair_proxy_model"]}
PREFIX = {"oracle": "o", "proxy": "p"}
ROLE_OF = {v: k for k, v in PREFIX.items()}
DEFAULT_USD = {"oracle": 0.00107, "proxy": 0.000035}   # plan's Batch $ per call, used until 50 calls are measured
MAX_TRIES = 3             # sends by batch (first + 2 resends); then `retry` (direct, up to 16,000 output tokens)
NOT_A_TRY = ("expired", "canceled")        # batch-level outcomes that say nothing about the request
P_REC, P_PAIRS, P_PILOT, P_PROXY = (os.path.join(RUN, f) for f in
                                    ("records.jsonl", "pairs.csv", "pilot.csv", "proxy.csv"))
P_RESULTS, P_BATCHES, P_SMOKE = (os.path.join(RUN, f) for f in ("results.jsonl", "batches.jsonl", "smoke.jsonl"))
P_SHA, P_COMMIT = os.path.join(RUN, "amendment.sha256"), os.path.join(RUN, "amendment_commit.txt")
P_FIT, P_PSTATS = os.path.join(RUN, "pilot_fit.npz"), os.path.join(RUN, "pilot_stats.json")


# ---------------------------------------------------------------- ids
def pair_id(i, j):
    return f"L{i:03d}_R{j:03d}"


def split_pair(u):
    a, b = u.split("_")
    return int(a[1:]), int(b[1:])


def cid(role, u):
    i, j = split_pair(u)
    return f"{PREFIX[role]}0-{i * 1000 + j}"       # custom_id allows [A-Za-z0-9_-]


def role_of(c):
    return ROLE_OF[c[0]]


def uid_of(c):
    k = int(c.split("-")[1])
    return pair_id(k // 1000, k % 1000)


def ids_for(which):
    return [r["unit_id"] for r in read_csv(P_PILOT if which == "pilot" else P_PAIRS)]


def all_cids(which):
    ids = ids_for(which)
    return [cid(role, u) for role in ROLES for u in ids]


# ---------------------------------------------------------------- data
def records():
    """{'L': [...300], 'R': [...300]}; each record has idx, review_id, movie_id, title, text, verdict."""
    out = {"L": [], "R": []}
    for r in jl_read(P_REC):
        out[r["side"]].append(r)
    return out


def excluded_movies():
    src = D.get("exclude_movies_of")
    if not src:
        return set()
    return {r["movie_id"] for r in read_csv(os.path.join(ROOT, *src.split("/")))}


def cmd_prepare(a):
    import pandas as pd
    os.makedirs(RUN, exist_ok=True)
    mv = pd.read_csv(os.path.join(RAW, "rotten_tomatoes_movies.csv"), usecols=["id", "title"])
    rv = pd.read_csv(os.path.join(RAW, "rotten_tomatoes_movie_reviews.csv"),
                     usecols=["id", "reviewId", "reviewText", "scoreSentiment"])
    titles = mv.dropna().drop_duplicates("id").set_index("id")["title"].to_dict()
    rv = rv[rv["scoreSentiment"].isin(["POSITIVE", "NEGATIVE"]) & rv["id"].isin(titles.keys())].copy()
    rv["text"] = rv["reviewText"].map(lambda t: clean(t) if isinstance(t, str) else "")
    n = rv["text"].str.len()
    rv = rv[(n >= D["min_review_chars"]) & (n <= D["max_review_chars"])]
    rv = rv.drop_duplicates("reviewId").drop_duplicates(["id", "text"])
    counts = rv.groupby("id").size()
    excl = excluded_movies()
    eligible = sorted(m for m in counts[counts >= D["min_reviews_per_movie"]].index if m not in excl)
    print(f"movies with >= 60 usable reviews: {int((counts >= 60).sum())}; with >= {D['min_reviews_per_movie']}: "
          f"{int((counts >= D['min_reviews_per_movie']).sum())}, of which outside W4 ({len(excl)} excluded): "
          f"{len(eligible)}")
    if len(eligible) < D["movies"]:
        raise SystemExit(f"only {len(eligible)} movies are eligible")
    rng = random.Random(D["seed"])
    movies = sorted(rng.sample(eligible, D["movies"]))
    k = D["reviews_per_side_per_movie"]
    side = {"L": [], "R": []}
    for m in movies:
        sub = rv[rv["id"] == m].sort_values("reviewId")
        pick = rng.sample(list(sub.itertuples(index=False)), 2 * k)
        for s, chunk in (("L", pick[:k]), ("R", pick[k:])):
            side[s] += [dict(review_id=str(r.reviewId), movie_id=m, title=clean(titles[m]), text=r.text,
                             verdict=r.scoreSentiment) for r in chunk]
    for s in side:
        rng.shuffle(side[s])
    with open(P_REC, "w", encoding="utf8") as f:
        for s in ("L", "R"):
            for i, r in enumerate(side[s]):
                f.write(json.dumps(dict(side=s, idx=i, **r)) + "\n")
    L, R = side["L"], side["R"]
    rows = [[pair_id(i, j), int(l["movie_id"] == r["movie_id"] and l["verdict"] == r["verdict"]),
             int(l["movie_id"] == r["movie_id"])] for i, l in enumerate(L) for j, r in enumerate(R)]
    write_csv(P_PAIRS, ["unit_id", "gold", "same_movie"], rows)
    pilot = sorted(rng.sample([r[0] for r in rows], D["pilot_pairs"]))
    write_csv(P_PILOT, ["unit_id"], [[u] for u in pilot])
    os.makedirs(WL, exist_ok=True)
    write_csv(os.path.join(WL, "records.csv"), ["side", "idx", "review_id", "movie_id"],
              [[s, i, r["review_id"], r["movie_id"]] for s in ("L", "R") for i, r in enumerate(side[s])])
    pos = sum(r[1] for r in rows)
    same = sum(r[2] for r in rows)
    chars = sorted(len(r["text"]) for r in L + R)
    gold = {r[0]: r[1] for r in rows}
    print(f"chosen movies: {movies}")
    for m in movies:
        v = [r["verdict"] for r in L + R if r["movie_id"] == m]
        p = v.count("POSITIVE") / len(v)
        print(f"  {m:40s} {titles[m][:40]:40s} positive share {p:.2f}; same-verdict pair rate {p * p + (1 - p) ** 2:.3f}"
              f" (expected)")
    print(f"N = {len(rows)} pairs; same-movie pairs {same} ({same / len(rows):.3f}); gold positives {pos} "
          f"(pi = {pos / len(rows):.4f}; within movie {pos / same:.3f}); median review {chars[len(chars) // 2]} chars; "
          f"pilot {len(pilot)} pairs ({sum(gold[u] for u in pilot)} gold positives)")


def cmd_embed(a):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    rec = records()
    model = SentenceTransformer(PROMPTS["proxy_model"])
    E = {s: model.encode([f"Movie: {r['title']}. Review: {r['text']}" for r in rec[s]],
                         normalize_embeddings=True, batch_size=64) for s in ("L", "R")}
    S = np.clip(E["L"] @ E["R"].T, 0, 1)     # as W4: cosine clipped to [0, 1]
    write_csv(P_PROXY, ["unit_id", "proxy_emb"],
              [[pair_id(i, j), f"{S[i, j]:.6f}"] for i in range(S.shape[0]) for j in range(S.shape[1])])
    pr = read_csv(P_PAIRS)
    y = np.array([int(r["gold"]) for r in pr])
    same = np.array([int(r["same_movie"]) for r in pr]).astype(bool)
    s = S.ravel()
    from sklearn.metrics import roc_auc_score
    print(f"wrote {P_PROXY}: {s.size} scores, range [{s.min():.3f}, {s.max():.3f}]; AUC vs gold {roc_auc_score(y, s):.3f}; "
          f"same vs different movie {roc_auc_score(same, s):.4f}; gold within a movie {roc_auc_score(y[same], s[same]):.3f}")
    for name, m in (("same-movie", same), ("cross-movie", ~same)):
        q = np.quantile(s[m], [0, .01, .05, .5, .95, .99, 1])
        print(f"  {name:11s} quantiles 0/1/5/50/95/99/100%: " + " ".join(f"{v:.3f}" for v in q))


# ---------------------------------------------------------------- requests
def request_params(role, u, rec, max_tokens=None):
    i, j = split_pair(u)
    instr = PROMPTS["oracle_instruction" if role == "oracle" else "proxy_instruction"]
    user = (f"{record_block('a', rec['L'][i])}\n\n{record_block('b', rec['R'][j])}\n\n"
            f"Question: {PRED['question']}\n\n{instr}")
    return dict(model=MODELS[role], max_tokens=max_tokens or (4000 if role == "oracle" else 2000),
                system=PROMPTS["system"], messages=[{"role": "user", "content": user}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMAS[role]}})


def make_pool():
    """The key pool, restricted to KEY. A function so a dry run can swap in fake clients."""
    return KeyPool(only=[KEY])


def counts_as_try(row):
    err = row.get("error") or ""
    return row.get("value") is None and not is_credit_error(err) and not any(err.startswith(w) for w in NOT_A_TRY)


def done_and_pending():
    res = jl_read(P_RESULTS)
    done = {r["custom_id"] for r in res if r.get("value") is not None}
    tries = {}
    for r in res:
        if counts_as_try(r) and not r.get("direct"):
            tries[r["custom_id"]] = tries.get(r["custom_id"], 0) + 1
    pending = set()
    for b in jl_read(P_BATCHES):
        if not b.get("collected"):
            pending.update(b["custom_ids"])
    return done, pending, tries


# ---------------------------------------------------------------- money
def per_call_usd(rows):
    """Mean Batch $ per call by role over rows with usage (direct calls excluded); and the count per role."""
    out, n = {}, {}
    for role in ROLES:
        cs = [cost(r["model"], r["usage"]) for r in rows if r.get("role") == role and r.get("usage")
              and not r.get("direct")]
        n[role] = len(cs)
        if cs:
            out[role] = sum(cs) / len(cs)
    return out, n


def spent_usd():
    s = sum(cost(r["model"], r["usage"], batch=False) for r in jl_read(P_SMOKE) if r.get("usage"))
    s += sum(cost(r["model"], r["usage"], batch=not r.get("direct")) for r in jl_read(P_RESULTS) if r.get("usage"))
    return s


def projection(which):
    """(spent so far, estimate for every request of `which` without a result, $ per call used)."""
    res = jl_read(P_RESULTS)
    pc, n = per_call_usd(res)
    per = {role: pc[role] if n[role] >= 50 else max(DEFAULT_USD[role], pc.get(role, 0.0)) for role in ROLES}
    done = {r["custom_id"] for r in res if r.get("value") is not None}
    est = sum(per[role_of(c)] for c in all_cids(which) if c not in done)
    return spent_usd(), est, per


def check_cap(which, label):
    spent, est, per = projection(which)
    print(f"{label}: spent ${spent:.4f}; requests of set '{which}' still without a result about ${est:.3f} "
          f"(${per['oracle']:.6f} per Opus call, ${per['proxy']:.6f} per Haiku call); projected ${spent + est:.3f} "
          f"(cap ${CAP_USD:.2f})")
    if spent + est > CAP_USD:
        print("STOP: the projection exceeds the cap; nothing is sent")
        return False
    return True


# ---------------------------------------------------------------- the amendment
def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def git_head_blob(rel):
    try:
        out = subprocess.run(["git", "-C", ROOT, "show", f"HEAD:{rel}"], capture_output=True, check=True)
        return out.stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def full_pass_started():
    pilot = set(all_cids("pilot")) if os.path.exists(P_PILOT) else set()
    return any(c not in pilot for b in jl_read(P_BATCHES) for c in b["custom_ids"])


def cmd_seal(a):
    """Record the SHA-256 of the amendment. Re-sealing is allowed only while no full-pass request has been sent."""
    os.makedirs(RUN, exist_ok=True)
    h = sha256(AMEND)
    if os.path.exists(P_SHA):
        old = open(P_SHA, encoding="utf8").read().split()[0]
        if old != h and full_pass_started():
            raise SystemExit(f"{AMEND_REL} changed after the full pass started (sealed {old}, now {h}); restore it")
    with open(P_SHA, "w", encoding="utf8") as f:
        f.write(f"{h}  {AMEND_REL}  sealed {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    print(f"amendment sha256 {h} -> {P_SHA}")


def check_amendment():
    """The full pass needs the sealed amendment, unchanged on disk and committed (HEAD holds the same text)."""
    if not os.path.exists(AMEND):
        return f"{AMEND_REL} does not exist"
    if not os.path.exists(P_SHA):
        return "the amendment is not sealed: run `seal` first"
    sealed = open(P_SHA, encoding="utf8").read().split()[0]
    if sha256(AMEND) != sealed:
        return f"{AMEND_REL} changed after it was sealed ({sealed})"
    head = git_head_blob(AMEND_REL)
    disk = open(AMEND, "rb").read()
    if head is None:
        return f"{AMEND_REL} is not committed: commit it, then run again"
    if head.replace(b"\r\n", b"\n") != disk.replace(b"\r\n", b"\n"):
        return f"the committed {AMEND_REL} differs from the file on disk: commit the sealed version"
    if not os.path.exists(P_COMMIT):
        commit = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%H %cI", "--", AMEND_REL],
                                capture_output=True, text=True).stdout.strip()
        with open(P_COMMIT, "w", encoding="utf8") as f:
            f.write(f"{commit}  {AMEND_REL}  checked {time.strftime('%Y-%m-%dT%H:%M:%S%z')} before the first "
                    f"full-pass request\n")
    return None


# ---------------------------------------------------------------- commands
def cmd_smoke(a):
    """Two direct calls per model, on the first gold-positive and the first gold-negative pilot pair. Only tokens,
    cost and whether the answer parsed are kept; the answers themselves are neither printed nor stored."""
    if not check_cap("pilot", "smoke"):
        return 4
    rec = records()
    gold = {r["unit_id"]: int(r["gold"]) for r in read_csv(P_PAIRS)}
    ids = ids_for("pilot")
    us = [next(u for u in ids if gold[u] == 1), next(u for u in ids if gold[u] == 0)]
    pool = make_pool()
    rows = []
    for role in ("oracle", "proxy"):
        for u in us:
            msg = pool.call(lambda c: c.messages.create(**request_params(role, u, rec)))
            val, err = parse(role, msg)
            ud = usage_dict(msg.usage)
            rows.append(dict(role=role, unit_id=u, model=msg.model, usage=ud, ok=val is not None, error=err,
                             stop=msg.stop_reason, key=pool.label, created=time.strftime("%Y-%m-%dT%H:%M:%S")))
            print(f"[{pool.label}] {role} {u} model={msg.model} ok={val is not None} err={err} usage={ud} "
                  f"cost=${cost(msg.model, ud, batch=False):.5f} (batch ${cost(msg.model, ud):.5f})")
    jl_append(P_SMOKE, rows)
    return 0 if all(r["ok"] for r in rows) else 1


def out_of_keys(msg):
    print(f"STOPPED: {msg}\n  Everything collected so far is saved in {P_RESULTS}; nothing is lost.\n"
          f"  Add credit to the account of key '{KEY}', then run `run --set all` again: it sends only what is missing.")


def cmd_submit(a):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    if a.set == "all":
        why = check_amendment()
        if why:
            print(f"REFUSED: {why}")
            return 5
    done, pending, tries = done_and_pending()
    todo = [c for c in all_cids(a.set) if c not in done and c not in pending and tries.get(c, 0) < MAX_TRIES]
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        print("nothing to submit: every request has a result, is in a running batch, or needs `retry`")
        return 0
    if not check_cap(a.set, "submit"):
        return 4
    rec = records()
    pool = make_pool()
    sent = 0
    try:
        preflight(pool)
        for s in range(0, len(todo), MAX_PER_BATCH):
            chunk = todo[s:s + MAX_PER_BATCH]
            reqs = [Request(custom_id=c, params=MessageCreateParamsNonStreaming(**request_params(role_of(c), uid_of(c),
                                                                                                 rec)))
                    for c in chunk]
            try:
                batch = pool.call(lambda cl: cl.messages.batches.create(requests=reqs))
            except anthropic.RateLimitError as e:
                print(f"batch creation rate-limited ({getattr(e, 'message', e)}); {len(todo) - sent} requests wait "
                      f"for the next round")
                return 6
            roles = sorted({role_of(c) for c in chunk})
            jl_append(P_BATCHES, [{"batch_id": batch.id, "key": pool.label, "roles": roles,
                                   "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                   "custom_ids": [r["custom_id"] for r in reqs], "collected": False}])
            sent += len(reqs)
            print(f"submitted {len(reqs)} requests ({'/'.join(roles)}) as {batch.id} on key '{pool.label}'", flush=True)
    except NoKeysLeft as e:
        print(f"submitted {sent} of {len(todo)} requests before the key ran out")
        out_of_keys(str(e))
        return 3
    return 0


def _row(c, msg, extra):
    role = role_of(c)
    row = dict(custom_id=c, role=role, predicate=PRED["name"], unit_id=uid_of(c), value=None, **extra)
    val, err = parse(role, msg)
    if msg.model != MODELS[role]:
        val, err = None, f"model mismatch: {msg.model}"
    row.update(value=val, error=err, model=msg.model, usage=usage_dict(msg.usage), stop=msg.stop_reason)
    return row


def _save_batches(batches):
    tmp = P_BATCHES + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        for bb in batches:
            f.write(json.dumps(bb) + "\n")
    os.replace(tmp, P_BATCHES)


def cmd_collect(a):
    pool = make_pool()
    batches = jl_read(P_BATCHES)
    have = {r.get("batch_id") for r in jl_read(P_RESULTS)}
    credit = 0
    for b in batches:
        if b.get("collected"):
            continue
        if b["batch_id"] in have:            # results were appended but the flag was not saved (crash): never twice
            b["collected"] = True
            _save_batches(batches)
            continue
        if b["key"] not in pool.labels:
            print(f"{b['batch_id']}: created on key '{b['key']}', which this runner does not use; skipped")
            continue
        client = pool.client_for(b["key"])
        info = client.messages.batches.retrieve(b["batch_id"])
        if info.processing_status != "ended":
            rc = info.request_counts
            print(f"{b['batch_id']}: {info.processing_status} ({rc.succeeded} done, {rc.processing} running)",
                  flush=True)
            continue
        out, failed = [], {}
        for res in client.messages.batches.results(b["batch_id"]):
            extra = dict(batch_id=b["batch_id"], key=b["key"])
            if res.result.type == "succeeded":
                row = _row(res.custom_id, res.result.message, extra)
            else:
                err = res.result.type
                if err == "errored":
                    e = res.result.error
                    err = f"errored: {getattr(getattr(e, 'error', e), 'message', e)}"
                row = dict(custom_id=res.custom_id, role=role_of(res.custom_id), predicate=PRED["name"],
                           unit_id=uid_of(res.custom_id), value=None, error=err, **extra)
            if row["value"] is None:
                failed[row["error"]] = failed.get(row["error"], 0) + 1
                credit += is_credit_error(row["error"])
            out.append(row)
        jl_append(P_RESULTS, out)
        b["collected"] = True
        _save_batches(batches)               # save the flag after every batch, so a crash never loses track
        ok = sum(r["value"] is not None for r in out)
        print(f"{b['batch_id']}: collected {ok}/{len(out)} ok" + (f"; failed {failed}" if failed else ""), flush=True)
    if credit:
        print(f"{credit} requests failed for lack of credit; they are resent once the account has credit")
    return 0


def cmd_run(a):
    """submit, then poll and collect every `every` seconds until every request of the set has a result. Exit 3:
    out of credit with nothing left running (everything collected is kept); 4: cap; 5: amendment check failed or
    requests need `retry`. Safe to start again at any time."""
    while True:
        done, pending, tries = done_and_pending()
        left = [c for c in all_cids(a.set) if c not in done]
        if not left:
            print(f"all {len(all_cids(a.set))} requests of set '{a.set}' have a result", flush=True)
            return 0
        resend = [c for c in left if c not in pending and tries.get(c, 0) < MAX_TRIES]
        if resend:
            rc = cmd_submit(argparse.Namespace(set=a.set, limit=0))
            if rc in (4, 5):
                return rc
            if rc == 3:
                done, pending, _ = done_and_pending()
                if not pending:
                    return 3
                print(f"waiting for {len(pending)} requests already running before stopping", flush=True)
        elif not pending:
            print(f"{len(left)} requests failed {MAX_TRIES} times by batch: run `retry`", flush=True)
            return 5
        time.sleep(a.every)
        cmd_collect(a)


def cmd_retry(a):
    """Direct calls with up to 16,000 output tokens for requests that failed MAX_TRIES times by batch."""
    if not check_cap(a.set, "retry"):
        return 4
    done, pending, tries = done_and_pending()
    left = [c for c in all_cids(a.set) if c not in done and c not in pending and tries.get(c, 0) >= MAX_TRIES]
    if not left:
        print("nothing to retry")
        return 0
    rec = records()
    pool = make_pool()
    rows = []
    try:
        for c in left:
            msg = pool.call(lambda cl: cl.messages.create(**request_params(role_of(c), uid_of(c), rec,
                                                                           max_tokens=16000)))
            row = _row(c, msg, dict(direct=True, key=pool.label, batch_id="direct"))
            rows.append(row)
            jl_append(P_RESULTS, [row])
            print(f"retry {c}: ok={row['value'] is not None} err={row['error']}")
    except NoKeysLeft as e:
        out_of_keys(str(e))
        return 3
    return 0


def best():
    b = {}
    for r in jl_read(P_RESULTS):
        if r.get("value") is not None:
            b[r["custom_id"]] = r
    return b


def gold_same():
    pr = read_csv(P_PAIRS)
    return ({r["unit_id"]: int(r["gold"]) for r in pr}, {r["unit_id"]: int(r["same_movie"]) for r in pr})


def cmd_status(a):
    b = best()
    res = jl_read(P_RESULTS)
    done, pending, tries = done_and_pending()
    N = len(ids_for("all"))
    have = {role: sum(1 for c in b if role_of(c) == role) for role in ROLES}
    print(f"Opus {have['oracle']} of {N} pairs, Haiku {have['proxy']} of {N}; waiting in unfinished batches: "
          f"{len(pending)}; failed attempts: {sum(r.get('value') is None for r in res)} "
          f"(counted as tries: {sum(tries.values())})")
    pc, n = per_call_usd(res)
    toks = {role: [r["usage"] for r in res if r.get("role") == role and r.get("usage")] for role in ROLES}
    for role in ROLES:
        if toks[role]:
            ti = sum(u["input_tokens"] for u in toks[role]) / len(toks[role])
            to = sum(u["output_tokens"] for u in toks[role]) / len(toks[role])
            print(f"  {MODELS[role]}: {n[role]} billed batch calls, ${pc.get(role, 0):.6f} per call "
                  f"(mean {ti:.1f} in / {to:.1f} out tokens)")
    spent, est, per = projection("all")
    print(f"spent ${spent:.4f} (smoke included); the rest of the full set about ${est:.2f}; projected ${spent + est:.2f} "
          f"(cap ${CAP_USD:.2f})")
    gold, same = gold_same()
    orc = {uid_of(c): r["value"] for c, r in b.items() if role_of(c) == "oracle"}
    if orc:
        tp = sum(1 for u, v in orc.items() if v == 1 and gold[u] == 1)
        fp = sum(1 for u, v in orc.items() if v == 1 and gold[u] == 0)
        fn = sum(1 for u, v in orc.items() if v == 0 and gold[u] == 1)
        tn = len(orc) - tp - fp - fn
        cross_pos = sum(1 for u, v in orc.items() if v == 1 and not same[u])
        print(f"Opus vs gold on {len(orc)} pairs: agree {(tp + tn) / len(orc):.4f}; TP {tp} FP {fp} FN {fn} TN {tn}; "
              f"Opus positive rate {(tp + fp) / len(orc):.4f}, gold {(tp + fn) / len(orc):.4f}; "
              f"Opus yes on different-movie pairs: {cross_pos}")


# ---------------------------------------------------------------- pilot statistics and the simulation's fit
def cmd_pilot(a):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    ids = ids_for("pilot")
    b = best()
    gold, same = gold_same()
    proxy = {r["unit_id"]: float(r["proxy_emb"]) for r in read_csv(P_PROXY)}
    rec = records()
    movie = {}
    for u in ids:
        i, j = split_pair(u)
        movie[u] = rec["L"][i]["movie_id"] if rec["L"][i]["movie_id"] == rec["R"][j]["movie_id"] else None
    miss = [u for u in ids if cid("oracle", u) not in b or cid("proxy", u) not in b]
    if miss:
        raise SystemExit(f"{len(miss)} pilot pairs lack an Opus label or a Haiku score; run `run --set pilot` again")
    o = np.array([b[cid("oracle", u)]["value"] for u in ids]).astype(bool)
    h = np.array([b[cid("proxy", u)]["value"] for u in ids], float)
    g = np.array([gold[u] for u in ids]).astype(bool)
    sm = np.array([same[u] for u in ids]).astype(bool)
    e = np.array([proxy[u] for u in ids], float)
    st = {"pairs": len(ids), "same_movie_pairs": int(sm.sum()), "opus_positives": int(o.sum()),
          "pi_opus_pilot": float(o.mean()), "pi_gold_pilot": float(g.mean())}
    allg = np.array([int(r["gold"]) for r in read_csv(P_PAIRS)])
    alls = np.array([int(r["same_movie"]) for r in read_csv(P_PAIRS)]).astype(bool)
    st["pi_gold_universe"] = float(allg.mean())
    st["gold_within_movie_universe"] = float(allg[alls].mean())
    st["opus_within_movie_pilot"] = float(o[sm].mean())
    st["opus_vs_gold"] = dict(agree=float((o == g).mean()), TP=int((o & g).sum()), FP=int((o & ~g).sum()),
                              FN=int((~o & g).sum()), TN=int((~o & ~g).sum()),
                              opus_yes_cross_movie=int((o & ~sm).sum()))
    st["auc"] = {"haiku_vs_opus_all": float(roc_auc_score(o, h)),
                 "haiku_vs_opus_within_movie": float(roc_auc_score(o[sm], h[sm])),
                 "minilm_vs_opus_all": float(roc_auc_score(o, e)),
                 "minilm_vs_opus_within_movie": float(roc_auc_score(o[sm], e[sm])),
                 "minilm_same_vs_cross": float(roc_auc_score(sm, e))}
    per_movie = {}
    for m in sorted({v for v in movie.values() if v}):
        k = np.array([movie[u] == m for u in ids])
        per_movie[m] = dict(pairs=int(k.sum()), opus_rate=float(o[k].mean()),
                            haiku_auc=float(roc_auc_score(o[k], h[k])) if 0 < o[k].sum() < k.sum() else None)
    st["per_movie"] = per_movie
    dec = {}
    for lo in (0.1, 0.2, 0.4):
        for hi in (0.6, 0.8, 0.9):
            acc, rej = sm & (h >= hi), sm & (h < lo)
            dec[f"({lo:g},{hi:g})"] = dict(decided_share=float((acc | rej).sum() / sm.sum()),
                                          accepted=int(acc.sum()), rejected=int(rej.sum()),
                                          false_accepts=int((acc & ~o).sum()), false_rejects=int((rej & o).sum()))
    st["haiku_decides_same_movie"] = dec
    st["haiku_cross_movie_below_0.1"] = float((h[~sm] < 0.1).mean())
    vals, cnts = np.unique(np.round(h[sm] * 100).astype(int), return_counts=True)
    st["haiku_same_movie_score_counts"] = {int(v): int(c) for v, c in zip(vals, cnts)}
    res = jl_read(P_RESULTS)
    pc, n = per_call_usd([r for r in res if r.get("unit_id") in set(ids)])
    tok = {role: {k: float(np.mean([r["usage"][k] for r in res if r.get("role") == role and r.get("usage")]))
                  for k in ("input_tokens", "output_tokens")} for role in ROLES}
    st["usd_per_call_batch"] = pc
    st["tokens_per_call"] = tok
    st["c_haiku"] = pc["proxy"] / pc["oracle"]
    st["spent_usd"] = spent_usd()
    N = len(allg)
    st["full_pass_projection_usd"] = st["spent_usd"] + (N - len(ids)) * (pc["oracle"] + pc["proxy"])
    json.dump(st, open(P_PSTATS, "w", encoding="utf8"), indent=2)
    print(json.dumps(st, indent=2))
    # the fit read by `make_synthetic.py pilotfit`: the universe's pair structure (free: no model call), and the
    # pilot's Opus labels and Haiku scores
    emb = np.array([float(r["proxy_emb"]) for r in read_csv(P_PROXY)], np.float32)
    pos = {u: k for k, u in enumerate(r["unit_id"] for r in read_csv(P_PAIRS))}
    np.savez_compressed(P_FIT, same=alls, gold=allg.astype(bool), emb=emb,
                        pilot_idx=np.array([pos[u] for u in ids]), pilot_opus=o, pilot_haiku=h.astype(np.float32),
                        c_haiku=np.array(st["c_haiku"]))
    print(f"wrote {P_PSTATS} and {P_FIT}")


# ---------------------------------------------------------------- export
def cmd_export(a):
    ids = ids_for("all")
    b = best()
    gold, same = gold_same()
    proxy = {r["unit_id"]: r["proxy_emb"] for r in read_csv(P_PROXY)}
    miss_o = [u for u in ids if cid("oracle", u) not in b]
    if miss_o:
        raise SystemExit(f"{len(miss_o)} pairs have no Opus label: W6 is not complete")
    miss_h = [u for u in ids if cid("proxy", u) not in b]
    rows = [[u, b[cid("oracle", u)]["value"], proxy[u],
             f"{b[cid('proxy', u)]['value']:.2f}" if cid("proxy", u) in b else "0.50", gold[u], same[u]] for u in ids]
    out = os.path.join(WL, "all")
    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, f"{PRED['name']}.csv"),
              ["unit_id", "oracle", "proxy_emb", "proxy_haiku", "gold", "same_movie"], rows)
    write_csv(os.path.join(out, "units.csv"), ["unit_id"], [[u] for u in ids])
    calls = [b[cid(role, u)] for role in ROLES for u in ids if cid(role, u) in b]
    pc, n = per_call_usd(calls)
    c_h = pc["proxy"] / pc["oracle"]
    tok = {role: {k: int(sum(r["usage"][k] for r in calls if r["role"] == role)) for k in ("input_tokens",
                                                                                          "output_tokens")}
           for role in ROLES}
    notes = {"dataset": "Rotten Tomatoes critic reviews, Kaggle andrezaza/clapper-massive-rotten-tomatoes-movies-and-"
                        "reviews (v4), the Reviews task of FDJ and SemBench; 4 movies x 75 reviews per side, W4's "
                        "movies excluded",
             "license": "marked CC0 on Kaggle; scraped from rottentomatoes.com, texts belong to their authors; this "
                        "folder holds IDs, labels and scores only",
             "amendment": AMEND_REL, "oracle_model": MODELS["oracle"], "proxy_model": PROMPTS["proxy_model"],
             "pair_proxy_model": MODELS["proxy"],
             "costs": (f"oracle = 1 = the mean Batch $ per W6 Opus call over this pass (${pc['oracle']:.8f}); the "
                       f"embedding stage runs locally and is charged 0; the Haiku stage costs c_H = "
                       f"${pc['proxy']:.8f} / ${pc['oracle']:.8f} = {c_h:.6f}"),
             "usd_per_call_batch": pc, "tokens": tok, "haiku_missing_exported_as_0.5": len(miss_h),
             "oracle2": "gold = same movie id and same Rotten Tomatoes scoreSentiment",
             "same_movie": "1 when both reviews are about the same movie (from records.csv); used only for the "
                           "same-movie reference plan",
             "design": D, "date": time.strftime("%Y-%m-%d")}
    arms = {"spec_2s.json": ("W6 Rotten Tomatoes reviews join, MiniLM -> Opus (all)", ["proxy_emb"], [0.0]),
            "spec_3s.json": ("W6 Rotten Tomatoes reviews join, MiniLM -> Haiku -> Opus (all)",
                             ["proxy_emb", "proxy_haiku"], [0.0, c_h])}
    for fn, (name, cols, costs) in arms.items():
        spec = {"name": name, "units": "units.csv", "notes": notes,
                "predicates": [{"name": PRED["name"], "file": f"{PRED['name']}.csv", "oracle_column": "oracle",
                                "score_columns": cols, "stage_costs": costs, "oracle_cost": 1.0,
                                "oracle2_column": "gold"}]}
        json.dump(spec, open(os.path.join(out, fn), "w", encoding="utf8"), indent=2)
    print(f"wrote {os.path.relpath(out, ROOT).replace(os.sep, '/')}: {len(ids)} pairs, {len(miss_h)} without a Haiku score (exported as 0.50); "
          f"c_H = {c_h:.6f}; ${pc['oracle']:.6f} per Opus call, ${pc['proxy']:.6f} per Haiku call")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prepare", "embed", "smoke", "collect", "status", "pilot", "seal", "export"):
        sub.add_parser(c)
    for c in ("submit", "run", "retry"):
        s = sub.add_parser(c)
        s.add_argument("--set", choices=["pilot", "all"], default="pilot")
        if c == "submit":
            s.add_argument("--limit", type=int, default=0, help="send at most this many requests")
        if c == "run":
            s.add_argument("--every", type=float, default=60.0, help="seconds between polls")
    a = ap.parse_args()
    sys.exit(globals()[f"cmd_{a.cmd}"](a) or 0)


if __name__ == "__main__":
    main()

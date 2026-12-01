"""W4 real-model runner: one semantic join over Rotten Tomatoes critic reviews (resumable).

The join is the Reviews task of FDJ (Zeighami et al., PVLDB 19) and SemBench (Lao et al., VLDB 2026): a pair of
reviews matches when both are about the same movie and give the same verdict. Records show the movie title and
the review text. L and R are 300 reviews each, 30 per side from each of 10 movies, so N = 90,000 pairs.

    python scripts/run_w4_reviews.py prepare           # Kaggle CSVs -> records, pairs, gold labels, pilot subset
    python scripts/run_w4_reviews.py embed             # proxy: all-MiniLM-L6-v2 cosine per pair (local, free)
    python scripts/run_w4_reviews.py smoke             # 2 live oracle calls, to check keys and prompt
    python scripts/run_w4_reviews.py submit --set pilot   # or --set all
    python scripts/run_w4_reviews.py collect           # download finished batches (run again until done)
    python scripts/run_w4_reviews.py status            # progress, dollars, and agreement with the gold labels
    python scripts/run_w4_reviews.py export --set all  # CSVs + spec.json for scripts/build_universe.py
    python scripts/run_w4_reviews.py run --set all     # submit + poll + collect until done or out of credit

Credit running out is expected and safe. Every result is appended (and fsynced) to data/W4_run/results.jsonl the
moment it is downloaded, and every batch is logged in batches.jsonl before anything else happens. `submit` first
checks the current key with a 1-token call and skips keys with no credit; when all keys are empty it stops with
exit code 3 and a message. To resume: add credit (same key) or a new `label = key` line in api_keys.txt, keep old
lines until their batches are collected, and run `run --set all` again. It sends only the pairs still missing.

Data: the Kaggle dataset andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews (marked CC0 there; scraped
from rottentomatoes.com; the review texts belong to their authors). Put rotten_tomatoes_movies.csv and
rotten_tomatoes_movie_reviews.csv in data/raw/rt/. Texts stay in data/ (git-ignored); only IDs, labels and
scores are exported. The gold label (Rotten Tomatoes scoreSentiment and movie id) is kept as a second label.
"""
import argparse
import csv
import html
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from plancert.keypool import KeyPool  # noqa: E402
from run_w2_wiki import (BATCH_DISCOUNT, MAX_PER_BATCH, SCHEMAS, cost, jl_append, jl_read,  # noqa: E402,F401
                         parse, usage_dict)

PROMPTS = json.load(open(os.path.join(ROOT, "workloads", "W4", "prompts.json"), encoding="utf8"))
# Overridable for dry runs on fake data (tests); the defaults are the real locations.
WL = os.environ.get("W4_WL", os.path.join(ROOT, "workloads", "W4"))
RUN = os.environ.get("W4_RUN", os.path.join(ROOT, "data", "W4_run"))
RAW = os.environ.get("W4_RAW", os.path.join(ROOT, "data", "raw", "rt"))
D = PROMPTS["design"]
PRED = PROMPTS["predicates"][0]
ORACLE = PROMPTS["oracle_model"]
P_REC, P_PAIRS, P_PILOT = (os.path.join(RUN, f) for f in ("records.jsonl", "pairs.csv", "pilot.csv"))
P_PROXY, P_RESULTS, P_BATCHES = (os.path.join(RUN, f) for f in ("proxy.csv", "results.jsonl", "batches.jsonl"))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def clean(t):
    return " ".join(html.unescape(t or "").split())


# ---------------------------------------------------------------- data
def records():
    """{'L': [...300], 'R': [...300]}; each record has idx, review_id, movie_id, title, text, verdict."""
    out = {"L": [], "R": []}
    for r in jl_read(P_REC):
        out[r["side"]].append(r)
    return out


def pair_id(i, j):
    return f"L{i:03d}_R{j:03d}"


def split_pair(u):
    a, b = u.split("_")
    return int(a[1:]), int(b[1:])


def cid(u):
    i, j = split_pair(u)
    return f"o0-{i * 1000 + j}"      # custom_id allows [A-Za-z0-9_-]


def uid_of(custom_id):
    k = int(custom_id.split("-")[1])
    return pair_id(k // 1000, k % 1000)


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
    eligible = sorted(counts[counts >= D["min_reviews_per_movie"]].index)
    if len(eligible) < D["movies"]:
        raise SystemExit(f"only {len(eligible)} movies have >= {D['min_reviews_per_movie']} usable reviews")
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
    rows = [[pair_id(i, j), int(l["movie_id"] == r["movie_id"] and l["verdict"] == r["verdict"])]
            for i, l in enumerate(L) for j, r in enumerate(R)]
    write_csv(P_PAIRS, ["unit_id", "gold"], rows)
    pilot = sorted(rng.sample([r[0] for r in rows], D["pilot_pairs"]))
    write_csv(P_PILOT, ["unit_id"], [[u] for u in pilot])
    os.makedirs(WL, exist_ok=True)
    write_csv(os.path.join(WL, "records.csv"), ["side", "idx", "review_id", "movie_id"],
              [[s, i, r["review_id"], r["movie_id"]] for s in ("L", "R") for i, r in enumerate(side[s])])
    pos = sum(r[1] for r in rows)
    same = sum(l["movie_id"] == r["movie_id"] for l in L for r in R)
    chars = sorted(len(r["text"]) for r in L + R)
    print(f"eligible movies: {len(eligible)}; chosen: {movies}")
    for m in movies:
        v = [r["verdict"] for r in L + R if r["movie_id"] == m]
        print(f"  {m:40s} {titles[m][:40]:40s} positive share {v.count('POSITIVE') / len(v):.2f}")
    print(f"N = {len(rows)} pairs; same-movie pairs {same}; gold positives {pos} (pi = {pos / len(rows):.4f}); "
          f"median review {chars[len(chars) // 2]} chars; pilot {len(pilot)} pairs "
          f"({sum(dict(rows)[u] for u in pilot)} gold positives)")


def cmd_embed(a):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    rec = records()
    model = SentenceTransformer(PROMPTS["proxy_model"])
    E = {s: model.encode([f"Movie: {r['title']}. Review: {r['text']}" for r in rec[s]],
                         normalize_embeddings=True, batch_size=64) for s in ("L", "R")}
    # Score = cosine clipped to [0, 1]. Not (cos + 1) / 2: MiniLM cosines are rarely negative, so that map puts
    # almost every pair above 0.5 and the join grid's reject thresholds (<= 0.6) would never reject anything.
    S = np.clip(E["L"] @ E["R"].T, 0, 1)
    write_csv(P_PROXY, ["unit_id", "proxy_emb"],
              [[pair_id(i, j), f"{S[i, j]:.6f}"] for i in range(S.shape[0]) for j in range(S.shape[1])])
    gold = {r["unit_id"]: int(r["gold"]) for r in read_csv(P_PAIRS)}
    y = np.array([gold[pair_id(i, j)] for i in range(S.shape[0]) for j in range(S.shape[1])])
    s = S.ravel()
    from sklearn.metrics import roc_auc_score
    print(f"wrote {P_PROXY}: {s.size} scores, range [{s.min():.3f}, {s.max():.3f}]; AUC vs gold {roc_auc_score(y, s):.3f}")


# ---------------------------------------------------------------- oracle calls
def record_block(name, r):
    return f"<review_{name}>\nMovie: {r['title']}\nReview: {r['text']}\n</review_{name}>"


def request_params(u, rec):
    i, j = split_pair(u)
    user = (f"{record_block('a', rec['L'][i])}\n\n{record_block('b', rec['R'][j])}\n\n"
            f"Question: {PRED['question']}\n\n{PROMPTS['oracle_instruction']}")
    return dict(model=ORACLE, max_tokens=4000, system=PROMPTS["system"],
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMAS["oracle"]}})


def done_and_pending():
    done = {r["custom_id"] for r in jl_read(P_RESULTS) if r.get("value") is not None}
    pending = set()
    for b in jl_read(P_BATCHES):
        if not b.get("collected"):
            pending.update(b["custom_ids"])
    return done, pending


def ids_for(which):
    return [r["unit_id"] for r in read_csv(P_PILOT if which == "pilot" else P_PAIRS)]


def cmd_smoke(a):
    rec = records()
    gold = {r["unit_id"]: int(r["gold"]) for r in read_csv(P_PAIRS)}
    ids = ids_for("pilot")
    us = [next(u for u in ids if gold[u] == 1), next(u for u in ids if gold[u] == 0)]
    pool = KeyPool()
    for u in us:
        msg = pool.call(lambda c: c.messages.create(**request_params(u, rec)))
        val, err = parse("oracle", msg)
        ud = usage_dict(msg.usage)
        print(f"[{pool.label}] {u} gold={gold[u]} oracle={val} err={err} usage={ud} "
              f"cost=${cost(msg.model, ud, batch=False):.4f} (batch: ${cost(msg.model, ud):.4f})")


def make_pool():
    """The key pool. A function so the offline test can swap in fake clients."""
    return KeyPool()


CREDIT_WORDS = ("credit", "billing", "spend limit", "insufficient")


def is_credit_error(text):
    return any(w in (text or "").lower() for w in CREDIT_WORDS)


def preflight(pool):
    """One 1-token Haiku call on the current key (about $0.000001). An empty or rejected key is retired by
    pool.call and the next key is tried, so no batch is created on an account that has no credit left."""
    pool.call(lambda c: c.messages.create(model="claude-haiku-5-5", max_tokens=1,
                                          messages=[{"role": "user", "content": "ok"}]))


def out_of_keys(msg):
    print(f"STOPPED: {msg}\n  Everything collected so far is saved in {P_RESULTS}; nothing is lost.\n"
          "  Add credit to the account, or add a new 'label = key' line to api_keys.txt (keep the old lines\n"
          "  while their batches are still running), then run submit again: it sends only what is missing.")


def cmd_submit(a):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    from plancert.keypool import NoKeysLeft
    rec = records()
    done, pending = done_and_pending()
    todo = [u for u in ids_for(a.set) if cid(u) not in done | pending]
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        print("nothing to submit: every request has a result or is in a running batch")
        return 0
    pool = make_pool()
    sent = 0
    try:
        preflight(pool)
        for s in range(0, len(todo), MAX_PER_BATCH):
            chunk = todo[s:s + MAX_PER_BATCH]
            reqs = [Request(custom_id=cid(u), params=MessageCreateParamsNonStreaming(**request_params(u, rec)))
                    for u in chunk]
            batch = pool.call(lambda c: c.messages.batches.create(requests=reqs))
            jl_append(P_BATCHES, [{"batch_id": batch.id, "key": pool.label, "role": "oracle",
                                   "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   "custom_ids": [r["custom_id"] for r in reqs], "collected": False}])
            sent += len(reqs)
            print(f"submitted {len(reqs)} oracle requests as {batch.id} on key '{pool.label}'")
    except NoKeysLeft as e:
        print(f"submitted {sent} of {len(todo)} requests before the keys ran out")
        out_of_keys(str(e))
        return 3
    return 0


def cmd_collect(a):
    pool = make_pool()
    batches = jl_read(P_BATCHES)
    changed = False
    credit_failures = 0
    for b in batches:
        if b.get("collected"):
            continue
        if b["key"] not in pool.labels:
            print(f"{b['batch_id']}: created on key '{b['key']}', which is no longer in api_keys.txt. Put that line "
                  f"back to collect it (a batch can only be read by the account that created it).")
            continue
        client = pool.client_for(b["key"])
        info = client.messages.batches.retrieve(b["batch_id"])
        if info.processing_status != "ended":
            rc = info.request_counts
            print(f"{b['batch_id']}: {info.processing_status} ({rc.succeeded} done, {rc.processing} running)")
            continue
        out, failed = [], {}
        for res in client.messages.batches.results(b["batch_id"]):
            row = {"custom_id": res.custom_id, "role": "oracle", "predicate": PRED["name"],
                   "unit_id": uid_of(res.custom_id), "batch_id": b["batch_id"], "key": b["key"], "value": None}
            if res.result.type == "succeeded":
                msg = res.result.message
                val, err = parse("oracle", msg)
                if msg.model != ORACLE:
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
                credit_failures += is_credit_error(row["error"])
            out.append(row)
        jl_append(P_RESULTS, out)
        b["collected"] = True
        changed = True
        ok = sum(r["value"] is not None for r in out)
        print(f"{b['batch_id']}: collected {ok}/{len(out)} ok" + (f"; failed {failed} (re-run submit to resend)" if failed else ""))
        if changed:  # save the collected flag after every batch, so a crash never loses track
            tmp = P_BATCHES + ".tmp"
            with open(tmp, "w", encoding="utf8") as f:
                for bb in batches:
                    f.write(json.dumps(bb) + "\n")
            os.replace(tmp, P_BATCHES)
    if credit_failures:
        print(f"{credit_failures} requests failed for lack of credit. Add credit or a key, then run submit again.")
    return credit_failures


def cmd_run(a):
    """submit, then poll and collect every minute until every pair has a result. Stops cleanly (exit 3) when
    the keys run out and nothing is left running; everything collected is kept. Safe to start again."""
    while True:
        done, pending = done_and_pending()
        left = [u for u in ids_for(a.set) if cid(u) not in done]
        if not left:
            print(f"all {len(ids_for(a.set))} pairs have an oracle result")
            return 0
        if len(left) > len(pending):
            if cmd_submit(argparse.Namespace(set=a.set, limit=0)) == 3:
                done, pending = done_and_pending()
                if not pending:
                    return 3
                print(f"waiting for {len(pending)} requests already running before stopping")
        time.sleep(a.every)
        cmd_collect(a)   # requests that failed for credit are resent by the next submit, on a key that has some


def best_results():
    best = {}
    for r in jl_read(P_RESULTS):
        if r.get("value") is not None:
            best[r["unit_id"]] = r
    return best


def cmd_status(a):
    res = jl_read(P_RESULTS)
    best = best_results()
    done, pending = done_and_pending()
    N = len(ids_for("all"))
    print(f"oracle {ORACLE}: {len(best)} of {N} pairs; waiting in unfinished batches: {len(pending)}; "
          f"failed attempts: {len(res) - sum(r.get('value') is not None for r in res)}")
    if not best:
        return
    cs = [cost(r["model"], r["usage"]) for r in best.values()]
    avg = sum(cs) / len(cs)
    tin = sum(r["usage"]["input_tokens"] for r in best.values()) / len(best)
    tout = sum(r["usage"]["output_tokens"] for r in best.values()) / len(best)
    print(f"spent ${sum(cs):.2f}; ${avg:.5f} per call (mean {tin:.0f} in / {tout:.0f} out tokens); "
          f"all {N} pairs: about ${avg * N:.2f}")
    gold = {r["unit_id"]: int(r["gold"]) for r in read_csv(P_PAIRS)}
    tp = sum(1 for u, r in best.items() if r["value"] == 1 and gold[u] == 1)
    fp = sum(1 for u, r in best.items() if r["value"] == 1 and gold[u] == 0)
    fn = sum(1 for u, r in best.items() if r["value"] == 0 and gold[u] == 1)
    tn = len(best) - tp - fp - fn
    print(f"oracle vs gold: agree {(tp + tn) / len(best):.3f}; TP {tp} FP {fp} FN {fn} TN {tn}; "
          f"oracle positive rate {(tp + fp) / len(best):.4f}, gold {(tp + fn) / len(best):.4f}")


def cmd_export(a):
    ids = ids_for(a.set)
    best = best_results()
    gold = {r["unit_id"]: int(r["gold"]) for r in read_csv(P_PAIRS)}
    proxy = {r["unit_id"]: r["proxy_emb"] for r in read_csv(P_PROXY)}
    out = os.path.join(WL, a.set)
    os.makedirs(out, exist_ok=True)
    rows = [[u, best[u]["value"], proxy[u], gold[u]] for u in ids if u in best]
    missing = len(ids) - len(rows)
    write_csv(os.path.join(out, f"{PRED['name']}.csv"), ["unit_id", "oracle", "proxy_emb", "gold"], rows)
    write_csv(os.path.join(out, "units.csv"), ["unit_id"], [[u] for u in ids])
    spec = {"name": f"W4 Rotten Tomatoes reviews join ({a.set})", "units": "units.csv",
            "notes": {"dataset": "Rotten Tomatoes critic reviews, Kaggle andrezaza/clapper-massive-rotten-tomatoes-"
                                 "movies-and-reviews (v4), the Reviews task of FDJ and SemBench",
                      "license": "marked CC0 on Kaggle; scraped from rottentomatoes.com, texts belong to their "
                                 "authors; this file holds IDs, labels and scores only",
                      "oracle_model": ORACLE, "proxy_model": PROMPTS["proxy_model"],
                      "costs": "oracle = 1; the embedding stage runs locally and is charged 0",
                      "oracle2": "gold = same movie id and same Rotten Tomatoes scoreSentiment",
                      "design": D, "date": time.strftime("%Y-%m-%d")},
            "predicates": [{"name": PRED["name"], "file": f"{PRED['name']}.csv", "oracle_column": "oracle",
                            "score_columns": ["proxy_emb"], "stage_costs": [0.0], "oracle_cost": 1.0,
                            "oracle2_column": "gold"}]}
    json.dump(spec, open(os.path.join(out, "spec.json"), "w", encoding="utf8"), indent=2)
    print(f"wrote {os.path.relpath(out, ROOT).replace(os.sep, '/')}: {len(ids)} pairs, {missing} still missing an oracle result")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prepare", "embed", "smoke", "collect", "status"):
        sub.add_parser(c)
    for c in ("submit", "export", "run"):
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

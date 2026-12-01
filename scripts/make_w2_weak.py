"""Weaker-proxy variants of W2 (TODO P2; exploratory, post-freeze, not in HYPOTHESES.md).

Both replace the Haiku verbalized-confidence score with a local score built on all-MiniLM-L6-v2 embeddings of the
conversation (truncated by the model to its first 256 tokens):
  data/W2_weakest  zero-shot: cosine between the conversation and the predicate's question (workloads/W2/prompts.json).
  data/W2_weak     logistic regression on the embeddings, fit only on the 300 pilot units (data/W2_run/pilot.csv)
                   and their cached Opus labels; the 300 pilot units stay in the universe, as in the main study.
Scores are mapped to (0, 1] by their rank among the N units (empirical CDF), so the fixed StageGrid thresholds span
the score range. Scores are fixed before any replay; the replay's calibration samples never touch them.

Oracle labels are the cached Opus labels of data/W2, unchanged. The stage cost is kept at the Haiku value so that
the replay isolates proxy strength from proxy cost.

    python scripts/make_w2_weak.py            # reads data/W2 and data/W2_run/{units,pilot}.csv, texts.jsonl
"""
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from plancert.universe import Predicate, Universe  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    from sentence_transformers import SentenceTransformer
    base = Universe.load(os.path.join(ROOT, "data/W2"))
    units = [l.strip() for l in open(os.path.join(ROOT, "data/W2_run/units.csv"), encoding="utf-8")][1:]
    texts = {}
    with open(os.path.join(ROOT, "data/W2_run/texts.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            texts[r["unit_id"]] = r["text"]
    if len(units) != base.N or any(u not in texts for u in units):
        raise SystemExit("units.csv and texts.jsonl do not match the W2 universe")
    prompts = json.load(open(os.path.join(ROOT, "workloads/W2/prompts.json"), encoding="utf-8"))
    questions = {p["name"]: p["question"] for p in prompts["predicates"]}

    model = SentenceTransformer(MODEL)
    E = model.encode([texts[u] for u in units], normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    from sklearn.linear_model import LogisticRegression
    pilot = {l.strip() for l in list(open(os.path.join(ROOT, "data/W2_run/pilot.csv"), encoding="utf-8"))[1:]}
    is_pilot = np.array([u in pilot for u in units])
    assert is_pilot.sum() == 300
    variants = {
        "weakest": ("zero-shot cosine(conversation, predicate question)",
                    lambda p: E @ model.encode([questions[p.name]], normalize_embeddings=True)[0]),
        "weak": ("logistic regression on the embedding, fit on the 300 pilot units' Opus labels",
                 lambda p: LogisticRegression(C=1.0, max_iter=2000).fit(E[is_pilot], p.oracle[is_pilot])
                 .predict_proba(E)[:, 1]),
    }
    for tag, (desc, score) in variants.items():
        preds = []
        for p in base.predicates:
            raw = score(p)
            s = (rankdata(raw) / len(raw)).astype(np.float32)
            print(f"[{tag}] {p.name}: AUC vs Opus {roc_auc_score(p.oracle, s):.3f} "
                  f"(off-pilot {roc_auc_score(p.oracle[~is_pilot], s[~is_pilot]):.3f}; "
                  f"Haiku {roc_auc_score(p.oracle, p.scores[:, 0]):.3f}); base rate {p.oracle.mean():.3f}")
            preds.append(Predicate(p.name, p.oracle, s[:, None], p.stage_costs, p.oracle_cost))
        meta = dict(base.meta)
        meta["notes"] = dict(meta.get("notes", {}), proxy_model=f"{MODEL}, {desc}, rank-normalized",
                             variant=f"{tag} proxy (P2, exploratory, post-freeze)")
        out = os.path.join(ROOT, f"data/W2_{tag}")
        Universe(base.name.replace("(all)", f"({tag} proxy)"), preds, meta).save(out)
        print("wrote", out)


if __name__ == "__main__":
    main()

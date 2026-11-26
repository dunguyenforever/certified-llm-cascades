# W4 data: provenance and terms

- **Source:** Kaggle dataset `andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews` (v4), "Massive Rotten
  Tomatoes Movies & Reviews". Kaggle lists its license as CC0: Public Domain. Its description says the data was
  scraped from rottentomatoes.com on 2023-04-12. The same data backs the movie scenario of SemBench (Lao et al.,
  VLDB 2026) and the Reviews join of FDJ (Zeighami et al., PVLDB 19).
- **Caveat:** the review texts belong to their critics and publications, and the Rotten Tomatoes Terms of Use forbid
  data mining without written consent. We therefore treat the texts as third-party material.
- **What this repository holds:** review IDs and movie IDs (`records.csv`), the Opus oracle answers, the embedding
  proxy scores and the gold label per pair (`all/`). No review text is committed, uploaded or deposited; the texts
  stay in the git-ignored `data/` folder. To rebuild, download the Kaggle CSVs into `data/raw/rt/` and run
  `scripts/run_w4_reviews.py prepare` (fixed seed).
- **Model outputs:** produced with `claude-opus-5-5` under Anthropic's Commercial Terms; no model was trained on the
  texts.

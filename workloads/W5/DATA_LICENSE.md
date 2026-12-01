# W5 data: provenance and terms

- **Source:** W4's reviews. W5 is a semantic filter on the left review of each W4 pair, followed by W4's join, so it
  uses the same Kaggle dataset, `andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews` (v4), and the same 300
  left reviews. Provenance, license and caveats are those of `workloads/W4/DATA_LICENSE.md`: Kaggle lists the dataset
  as CC0, but the review texts belong to their critics and publications, and the Rotten Tomatoes Terms of Use forbid
  data mining without written consent, so we treat the texts as third-party material.
- **What this repository holds:** the Opus oracle answer and the Haiku proxy score of the filter per left review
  (`all/mentions_acting.csv`), and a copy of W4's join file (`all/same_movie_same_verdict.csv`). No review text is
  committed, uploaded or deposited. To rebuild, prepare W4 as in `workloads/W4/DATA_LICENSE.md`, then run
  `scripts/run_w5_filter.py`.
- **Model outputs:** produced with `claude-opus-5-5` and `claude-haiku-5-5` under Anthropic's Commercial Terms; no
  model was trained on the texts.

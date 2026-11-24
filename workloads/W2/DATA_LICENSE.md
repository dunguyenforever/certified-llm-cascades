# W2 data: source, license and attribution

**Source.** Conversations Gone Awry, Wikipedia version (CGA-WIKI), downloaded with ConvoKit
(`conversations-gone-awry-corpus`, 4,188 conversations). `scripts/run_w2_wiki.py prepare` downloads it into the
git-ignored `data/` folder. This repository does not contain the conversation text.

**License of the text.** The conversations are Wikipedia talk-page comments. Wikipedia text is licensed under
CC BY-SA 4.0 (and GFDL). The ConvoKit page for CGA-WIKI states no separate license. ConvoKit's page for its
full Wikipedia talk-page corpus says that data "is governed by the CC BY-SA license v4.0". We therefore treat
CGA-WIKI as CC BY-SA 4.0. ConvoKit's MIT license covers its code only.

**What we publish.** We publish only conversation IDs, the labels from the oracle model, and the proxy scores, in
`workloads/W2/<set>/*.csv`. To stay clear of ShareAlike questions, we release these files under
**CC BY-SA 4.0**. The code in this repository stays under MIT (see `LICENSE`).

**Attribution.** Text: Wikipedia contributors, Wikipedia talk pages (https://en.wikipedia.org), CC BY-SA 4.0. Dataset:
cite Zhang et al., "Conversations Gone Awry: Detecting Early Signs of Conversational Failure", ACL 2018; Chang and
Danescu-Niculescu-Mizil, "Trouble on the Horizon", EMNLP 2019; and the ConvoKit paper (Chang et al., SIGDIAL 2020).

**Privacy.** Editor account names are never sent to the model. Speakers are renamed "Editor A", "Editor B", and so
on per conversation, and names appear in no exported file.

**Model outputs.** The labels and scores come from Claude via the Anthropic API. Under Anthropic's Commercial Terms
(section B), the customer owns the outputs. The outputs are not used to train any model.

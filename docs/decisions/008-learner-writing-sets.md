# 008: two more report-only human sets of learner writing (M7, REBUILD.md §10 item 7)

Written 2026-12-01, before any document of these sets was scored.

## Why

Human false positives on school and learner writing are the main risk of an essay detector. The human sets so far
are PERSUADE and ASAP (US grades 6-12), ELLIPSE (English learners, grades 8-12), Kaggle's PERSUADE essays and Liang
et al.'s 91 TOEFL essays. REBUILD.md §10 item 7 asks for more, naming PELIC and W&I+LOCNESS.

## Sources

- **W&I+LOCNESS v2.1** (BEA-2019 shared task, University of Cambridge and UCLouvain CECL; downloaded 2026-12-01):
  Write & Improve submissions by learners of English at CEFR levels A, B and C (letters, stories, articles and essays
  sent to the platform between 2014 and 2019), and 50 essays by native English students from LOCNESS.
- **FCE v2.1** (Cambridge Learner Corpus, BEA-2019 release): First Certificate in English exam answers from 2000-2001,
  two per candidate.
- Licences (in the archives): non-commercial research and educational use; publications cite Yannakoudakis et al.
  2018 (W&I), Granger 1998 / CECL (LOCNESS) and Yannakoudakis et al. 2011 (FCE); no redistribution (LOCNESS), excerpts
  under 100 words only (W&I, FCE). Downloading the Cambridge archives enters their licence agreements. The texts stay
  in `data/raw/` (ignored) and are never committed; only aggregate results are.
- PELIC is not included: its text files are Git LFS objects, Git LFS is not installed here, and the Zenodo record
  holds only the repository with LFS pointers.

## Selection (fixed now)

- Texts of at least 150 words (whitespace tokens), as the PERSUADE set.
- One text per writer: per W&I user id where the file has one, per FCE candidate (exam script id); the first in
  `h(doc_id)` order.
- `wi`: up to 300 texts per level A, B and C (train and dev files, `h(doc_id)` order) and every LOCNESS essay that
  passes the length rule. `fce`: 500 texts in `h(doc_id)` order.
- Frozen id lists `data/processed/eval_wi_ids.json` and `eval_fce_ids.json` on the first build.

## Use

Report-only: scored with the shipped bundle and every later one, checked for 8-word-shingle overlap with training rows,
reported in `docs/RESULTS.md`. No design decision looks at them.

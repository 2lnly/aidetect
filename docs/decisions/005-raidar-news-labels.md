# 005: RaidarLLMDetect News "human" file mixes in GPT text (M7, label fix)

Written 2026-12-01, during M5, before any retraining. Model B r1 (`fe7f223ad4b900ac`) stays the bundle whose M5
results and parity verdict are reported; this decision changes the next bundle.

## How it was found

REBUILD.md §7 asks for a per-subset check after training: for every human subset, the share of OOF scores above
each threshold. In B r1's OOF scores, rows of `RaidarLLMDetect` `News/Human.json` are 19 of the 20 highest-scoring
training humans and 31 of the 58 training humans above the 'likely' threshold. Many sit at the meta-model's score
ceiling (3.563), which is also the 0.1% ('very likely') threshold, so that tier is almost unreachable (OOF TPR
0.04%). The first build excluded RaidarLLMDetect News rows by hand ("labels mixed upstream", FACTS §2.7). REBUILD.md
§6.2 allows re-applying such a category only when the rebuild's own audit confirms the label error without looking
at scores. The OOF scores only pointed at the file; the rule below uses no score.

## Score-free check (`scripts/audit_upstream.py`)

Raidar's News domain is Ghostbuster's Reuters data. Every text of `News/Human.json` and `News/GPT.json` was
matched by 8-word shingles against Ghostbuster's `reuter/` files (`human`: 1,000; `gpt`, `gpt_prompt1`,
`gpt_prompt2`, `gpt_semantic`, `gpt_writing`, `claude`: 1,000 each). A match is the file sharing the most shingles,
counted when it holds at least 50% of the text's shingles (the threshold of the audit's verbatim check).

| Raidar file | texts | matches a Ghostbuster human file | matches a GPT file | weak (< 50%) | no match |
|---|---|---|---|---|---|
| News/Human.json | 730 | 190 | 141 | 44 | 355 |
| News/GPT.json | 479 | 0 | 0 | 35 | 444 |

So 141 texts (19%) of the "human" file are verbatim copies of articles GPT wrote for Ghostbuster: the file's labels
are mixed upstream. Nothing score-free shows a label error in `News/GPT.json` (the first build thought it held wire
copy, from scores), so it is kept.

## Rule

Exclude every row from `News/Human.json` except those whose text matches a Ghostbuster human file: a row of a file
shown to mix labels cannot be trusted unless its own source is confirmed. In the corpora that is 37 of 39 rows (all
training rows: 14 GPT upstream, 3 weak, 20 unmatched); the 2 confirmed human rows stay. The exclusions go to
`data/processed/manual_exclusions.json` with one reason per row, applied by `scripts/audit_corpus.py`.

## Adoption

A label correction: adopted whatever the metrics, decided now. Retrain models A and B (two runs of B as separate
processes), and report in the next results: the OOF, in-distribution and held-out views next to B r1's, the
thresholds and which reference set fixes them, and the per-subset check.

## Trigger for a further decision (written now)

If after this fix the 'very likely' tier still has an OOF TPR under 5% (B r1: 0.04%), the meta-model's resolution at
the top of its range is a defect of its own: open a new decision with OOF-only criteria before trying any change.
(Edited after the retraining: this line first said "open decision 006"; that number went to the contamination fix.
The criterion is unchanged.)

## Outcome (recorded 2026-12-01, after retraining; OOF data only)

Retrained with decisions 005 and 006 (audit: 122 exclusions): B r3 and B r4 (separate processes) have identical
metrics; A r2 is the matching model A.

| | B r1 | B r3 |
|---|---|---|
| training rows (human / AI) | 9,282 / 12,104 | 9,218 / 12,104 |
| meta-model rounds (per-fold early stopping) | 62 (229, 45, 52, 156, 62) | 104 (204, 169, 56, 104, 49) |
| thresholds 0.1% / 1% / 5% (set by) | 3.563 / 2.888 / 1.512 (all humans / student / student) | 5.054 / 3.632 / 1.824 (student / school essays / school essays) |
| OOF 'very likely' TPR / FPR | 0.04% / 0.011% | 29.4% / 0.043% |
| OOF 'likely' TPR / FPR | 51.0% / 0.62% | 59.1% / 0.54% |
| OOF AUROC | 0.9366 | 0.9410 |

The trigger is not met (OOF 'very likely' TPR 29.4%, above 5%): the score ceiling went with the mislabelled rows, and
no further decision is opened for it. B r3 becomes the shipped bundle once the M6 verification of B r1 is finished.

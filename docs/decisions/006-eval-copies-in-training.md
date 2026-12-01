# 006: training rows that copy evaluation documents (M7, contamination fix)

Written 2026-12-01, during the M6 audit preparation, before any retraining. Model B r1 (`fe7f223ad4b900ac`) stays the
bundle whose M5 results are reported; this decision changes the next bundle, together with decision 005.

## How it was found

The audit's contamination check (scripts/audit_m6.py) found evaluation documents that a training row contains
almost whole: 18 TOEFL essays of the bias set (and their SlopBench copies) share 10 or more 8-word shingles with a
training row, up to 100% of their shingles. The first build reported no evaluation document outside GEDE sharing 30%
or more of its shingles with training (FACTS §6.2). The rows are human rows of `truth-mirror` `nonnative.test`, a
training family that redistributes Liang et al.'s TOEFL essays. M5 reports these sets with and without the
documents sharing at least 3 shingles (REBUILD.md §8.3), so no reported number depends on them; the training set
should still not hold copies of report-only documents.

A text-only scan of every training row against every document of the frozen evaluation sets (`eval_*_ids.json`,
17 sets) found 29 training rows (all human) that have at least 50% of their 8-word shingles in one evaluation
document:

| training rows (source, subset) | rows | evaluation set |
|---|---|---|
| truth-mirror, nonnative.test | 13 | bias 11, slop 2 |
| LLM-DetectAIve, samples | 4 | persuade |
| student writing (essay) | 3 | ib (one IB document) |
| LLM-AI-Generated-Text-Detection, train_v2_drcat_02 | 3 | splice 2, gedecmp 1 |
| truth-mirror, essay.test | 1 | persuade |
| ghostbuster-data, other/bawe | 1 | gedecmp |
| OUTFOX, test | 1 | splice |
| ELLIPSE-Corpus, train | 1 | gedecmp |

The 50% rule is the audit's verbatim threshold (decision 003; REBUILD.md §6.2): a training row that is mostly an
evaluation document is a copy of it, while a few shared shingles are stock phrases or quotations of a shared source
text.

## Rule

Exclude from training every training row with at least 50% of its 8-word shingles in one document of a frozen
evaluation set. The check is added to `scripts/audit_corpus.py` (check 7, text only) and writes one reason per row.
Evaluation documents are not changed; the frozen id lists stay as they are.

## Adoption

A contamination fix: adopted whatever the metrics, decided now. It is applied with decision 005 in the same
retraining (models A and B, two B runs as separate processes); the next results report the training views next to
B r1's and the evaluation sets with and without overlapping documents, as before.

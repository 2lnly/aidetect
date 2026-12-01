# 007: a larger reader pair (M7, REBUILD.md §10 item 4)

Written 2026-12-01, before any feature of a new pair was extracted. Items 1-3 of §10 (a test set of current top
models, Gemini coverage, rebalancing away from Claude) need paid API generation and the user's approval, which this
unattended session cannot get; they are left for the user. Item 4 is the next one that runs locally.

## Question

Do larger reader models of the same family (same tokenizer, so every feature keeps its definition) separate human
from AI text better out of fold than Qwen3-0.6B / Qwen3-1.7B?

## Candidate (fixed now)

- Observer **Qwen3-4B**, performer **Qwen3-8B** (instruct checkpoints, as the current pair; revisions pinned in
  `scripts/download_models.py` and `_provenance.tsv` when downloaded). Same settings as decision 002: float32, TF32
  off, `<|endoftext|>` prefix, 256-token chunks, 32 sampled tokens, assistant-context pass for the observer, hidden
  layers at 1/4, 1/2, 3/4 of the depth and the last one.
- Speed rule (decided now, not on results): if this pair extracts fewer than 1.5 corpus rows per second on a
  500-row benchmark of `corpus_public` (batch sizes tuned once for memory), use observer Qwen3-1.7B and performer
  Qwen3-4B instead, and say so here.
- Everything else is unchanged: same corpora and data audit (decisions 005 and 006), same folds, same training code;
  two B runs as separate processes and one A run.

## Adoption criteria (OOF view of model B only; written before any result)

Against B r3 (OOF AUROC 0.9410; TPR at matched 1% OOF FPR 65.5%; 'very likely' TPR 29.4%):

1. OOF AUROC at least 0.9460 (+0.005).
2. OOF TPR at matched 1% FPR (`threshold_at_fpr` on OOF humans) at least 68.5% (+3 points).
3. The 'very likely' tier stays reachable: OOF TPR at least 5%.
4. No human subset with at least 50 OOF rows has more than 4% of its rows above the 'likely' threshold (B r3's
   worst such subset: 2.0%, student theses).

All four must hold. If they do, the larger pair is adopted: the bundle records its scorer configuration, and every
evaluation set is scored again with it. Held-out and report-only results are reported afterwards whichever way the
decision goes, and are not used to decide. The time to score a 1,000-word document is reported next to the current
pair's (0.5 s on this GPU).

## Speed rule outcome (recorded before any feature of the pair was used)

The 500-row benchmark of `corpus_public` took 86 s (5.8 rows/s, batch 16): above 1.5 rows/s, so the candidate stays
Qwen3-4B / Qwen3-8B.

## Outcome (recorded 2026-12-01, from the OOF view only; `scripts/decision_check.py`)

B L1 and B L2 (separate processes, Qwen3-4B / Qwen3-8B features) are identical; A L1 is the matching model A.

| criterion | B r3 | B L1 | met |
|---|---|---|---|
| 1. OOF AUROC >= 0.9460 | 0.9410 | 0.9435 | **no** |
| 2. OOF TPR at matched 1% FPR >= 68.5% | 65.5% | 72.5% | yes |
| 3. OOF 'very likely' TPR >= 5% | 29.4% | 42.4% | yes |
| 4. worst human subset (n >= 50) above 'likely' <= 4% | 2.0% (student theses) | 3.4% (student lab reports) | yes |

**Not adopted**: all four criteria had to hold, and the OOF AUROC gain (+0.0025) is half the required +0.005. B r3
stays the shipped model. As written above, the held-out and report-only results of B L1 are reported anyway and are
not used to decide: held-out view (from the training report) AUROC 0.9922 and 87.6% 'likely' at 0.77% FPR, against
B r3's 0.9862 and 79.7% at 0.84%; the report-only sets are scored with B L1 afterwards. A later decision may
revisit the larger pair with its own criteria written beforehand; changing the outcome of this one after seeing those
results would defeat its purpose.

## Report-only results of B L1 (reported after the outcome; not used to decide)

Whole documents at each model's own default thresholds (`results/eval/<set>__659543080305b78e.json`):

| set | human likely / possibly: B r3 -> B L1 | AI likely: B r3 -> B L1 | AUROC: B r3 -> B L1 |
|---|---|---|---|
| asap_claude |  | 66.7% -> 85.4% |  |
| asap_human | 0.0% / 0.0% -> 0.0% / 0.0% |  |  |
| bench2026 | 0.0% / 1.6% -> 0.0% / 0.4% | 88.0% -> 93.8% | 0.9978 -> 0.9995 |
| bias | 0.3% / 3.1% -> 0.3% / 1.3% | 74.4% -> 84.1% | 0.9878 -> 0.9943 |
| ellipse | 0.0% / 0.2% -> 0.0% / 0.2% |  |  |
| famous | 0.0% / 0.0% -> 0.0% / 0.0% |  |  |
| fce | 0.0% / 0.6% -> 0.0% / 0.4% |  |  |
| fewshot |  | 22.0% -> 25.3% |  |
| fullia |  | 3.4% -> 20.7% |  |
| gedecmp | 0.0% / 0.0% -> 0.0% / 0.0% | 81.7% -> 87.3% | 0.9998 -> 0.9999 |
| humdet | 0.0% / 10.0% -> 1.3% / 4.7% | 94.7% -> 96.0% | 0.9990 -> 0.9988 |
| ib | 0.0% / 0.0% -> 0.0% / 0.0% |  |  |
| kaggle | 0.0% / 0.0% -> 0.0% / 0.0% | 30.4% -> 33.0% | 0.8797 -> 0.8729 |
| mixed |  | mixed 4.2% -> 12.5% |  |
| own |  | 55.9% -> 70.6% |  |
| persuade | 0.0% / 0.1% -> 0.0% / 0.0% |  |  |
| slop | 0.4% / 4.8% -> 0.4% / 2.0% | 99.7% -> 99.7% | 0.9999 -> 1.0000 |
| splice |  | mixed 0.0% -> 0.0% |  |
| textbook | 0.0% / 3.8% -> 0.0% / 0.0% |  |  |
| wi | 0.2% / 1.6% -> 0.4% / 1.6% |  |  |

B L1 detects more AI text on most sets and flags fewer humans as 'possibly', but flags 2 of Russell's 150 human
articles as 'likely' (B r3: none) and separates the Kaggle essays slightly worse. Scoring a 1,064-word document (warm,
this GPU): B r3 0.09 s and 10.5 GB of VRAM, B L1 0.26 s and 50.3 GB (the "0.5 s" above was a cold first call).
These results are now known: a later decision about this reader pair can no longer be blind to them, and has to say
so.

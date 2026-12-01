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

# 011: a fine-tuned encoder as one more stack input (M7, REBUILD.md §10 item 5)

Written 2026-12-02, before any encoder was trained and before the outcome of decision 010 or any attack-benchmark
result was known.

## Why

The stack's inputs are statistics of frozen reader models plus linear probes on their hidden states. Word-level
attacks (synonyms, paraphrase) remove much of the signal those statistics carry, and a gradient-boosted stack cannot
recover what its inputs lost. The detectors that stay robust under such attacks in recent evaluations are classifiers
fine-tuned end to end on attacked text (COLING 2025 GenAI Detection Task 3; Pangram's DAMAGE study; a 2026 study,
arXiv:2610.18151, in which synonym swaps cut Binoculars' TPR at 1% FPR from 0.74 to 0.30 while trained classifiers
barely moved). REBUILD.md §10 item 5 asks for this, adopted only if out-of-fold human false-positive criteria hold.

## Model and training (fixed now)

- ModernBERT-base (`answerdotai/ModernBERT-base`, Apache-2.0, safetensors; another model family than the Qwen3
  readers), a one-logit classification head, fine-tuned on the chunk texts: max 320 tokens, 1 epoch, AdamW lr 3e-5,
  linear decay after 6% warm-up, batch 32, bf16, weighted binary cross-entropy with the training weights, seed 0.
- Training rows: the original training rows plus the "T" augmentation of decision 010 (typo3, synonym15 on both
  classes; para_qwen4b on AI rows), whichever way decision 010 goes: a fine-tuned classifier needs attacked text.
- Cross-fitting on the frozen CV folds (`data/processed/folds.json`): for each fold, an encoder trained on the
  other folds scores that fold's rows (original and augmented): the out-of-fold feature `enc.logit`. A final encoder
  trained on every training row scores the test and mixed rows and is shipped in the bundle.
- The stack is decision 010's winner (B V1 if adopted, else B r3's configuration), with `enc.logit` as one more
  input and everything else unchanged.

## Adoption criteria (OOF only; candidate against the same stack without `enc.logit`)

1. OOF AUROC on the original rows at least the baseline's minus 0.002.
2. Some gain: OOF AUROC on the original rows at least +0.003, or OOF 'likely' TPR on `para_qwen4b` AI rows at least
   +5 points.
3. OOF 'likely' TPR on `typo3` and `synonym15` AI rows each at least the baseline's minus 1 point.
4. OOF 'likely' FPR at most 1.0% on the original human rows and at most 1.5% on `typo3` and `synonym15` human rows.
5. No human subset (original rows, at least 50 OOF rows) above 'likely' more than 4%; OOF 'very likely' TPR at
   least 5%.

All must hold. The attack benchmark and the evaluation sets are scored afterwards and reported either way, not used
to decide.

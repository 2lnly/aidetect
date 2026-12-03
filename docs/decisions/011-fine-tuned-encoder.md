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

## Outcome (recorded 2026-12-03, from the OOF view only; `scripts/decision_check_robust.py`)

Decision 010 was not adopted, so the stack is B r3's configuration with the augmented rows score-only (B Z1); the
candidate B E1 is the same stack with the encoder's out-of-fold logit as one more input. The encoder alone reaches an
OOF AUROC of 0.916 on the original rows (paraphrased AI rows against original humans: 0.955).

| criterion | B Z1 | B E1 | met |
|---|---|---|---|
| 1. clean OOF AUROC >= Z1 - 0.002 | 0.9413 | 0.9401 | yes |
| 2. gain: clean OOF AUROC >= Z1 + 0.003, or para_qwen4b TPR >= Z1 + 5 points | 0.9413; 71.2% | 0.9401; 67.2% | **no** |
| 3. typo3 / synonym15 AI 'likely' TPR >= Z1 - 1 point | 48.4% / 35.9% | 45.6% / 33.2% | **no** |
| 4. 'likely' FPR: original humans <= 1.0%, typo3 / synonym15 humans <= 1.5% | 0.55%; 0.22% / 0.11% | 0.37%; 0.15% / 0.08% | yes |
| 5. worst human subset <= 4%; 'very likely' TPR >= 5% | 2.0%; 28.4% | 1.9%; 21.2% | yes |

**Not adopted.** The encoder adds no out-of-fold separation, and its 1% threshold (set by pre-ChatGPT student
writing) rises from 3.60 to 4.00, so at its own thresholds it flags fewer AI rows.

For understanding, not for deciding (OOF, threshold-free): AUROC of attacked AI rows against the original human rows,
Z1 / V1 (decision 010) / E1: Qwen3-4B paraphrase 0.979 / 0.976 / 0.977; typo3 0.902 / 0.922 / 0.905; synonym15
0.865 / 0.904 / 0.869. LLM paraphrasing makes AI rows easier, not harder, to separate (the paraphraser is itself a
language model); word-level noise is the real weakness, and adversarial training recovers part of it at a cost in
clean separation (OOF AUROC 0.9413 -> 0.9389).

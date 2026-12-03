# 010: adversarial training on attacked training rows (robustness, M7)

Written 2026-12-02, before any augmented row was generated or scored, and before any attack-benchmark result
(decision 009) was seen.

## Idea

Detectors trained only on clean text learn surface cues that a paraphraser or a few typos remove. Training on
attacked AI text (labelled AI) and attacked human text (labelled human) asks the model for cues that survive the
attack, and keeps the attack itself from becoming a cue (typos and synonyms are applied to both classes). This is
the most consistently reported defence in the literature (e.g. RADAR, the RAID benchmark's adversarial training
results, commercial detectors' hard-negative mining).

## Augmentation (fixed now)

Only attacks marked "T" in decision 009, applied to every training row (train split, labels 0/1, after the data audit
with decisions 005 and 006), chunk by chunk:

- `typo3` and `synonym15` (corpus/attacks.py), on human and AI rows; the label is kept.
- `para_qwen4b` (Qwen3-4B paraphrase, same prompt and sampling as decision 009), on AI rows only, labelled AI. Human
  rows paraphrased by an LLM are not trained on either way (mixed text; a policy question).
- `homoglyph` and `zerowidth` are not used: the normaliser undoes them before scoring.
- An augmented row longer than the 256-token chunk limit is cut at the last sentence end inside the limit. It keeps
  its source row's CV family and fold (so no text crosses folds) and gets half its source row's training weight.
- The held-out attacks of decision 009 (typo8, synonym30, articles, shuffle, para_qwen4b_x3, para_llama3b,
  humanize_mistral7b, backtrans_phi4, dipper) are never used here, not even for validation.

## Runs

- Baseline `B Z1`: B r3's configuration with the augmented rows as score-only rows: they get out-of-fold scores
  but are left out of every fit (learned features, boosting, calibration, thresholds). Its numbers on the original
  rows must equal B r3's; this checks the score-only mechanism.
- Candidate `B V1` (and its repeat `B V2`, a separate process): the augmented rows are training rows. Augmented
  human rows also count as training humans for the thresholds, so the thresholds hold on perturbed human text.
- Model A gets the same treatment if the candidate is adopted.

## Adoption criteria (OOF only; candidate against B Z1, each at its own thresholds)

1. OOF AUROC on the original rows at least B Z1's minus 0.002.
2. OOF 'likely' TPR on `para_qwen4b` AI rows at least B Z1's plus 10 points.
3. OOF 'likely' TPR on `typo3` and on `synonym15` AI rows each at least B Z1's minus 1 point.
4. OOF 'likely' FPR at most 1.0% on the original human rows and at most 1.5% on the `typo3` and on the `synonym15`
   human rows.
5. No human subset (original rows, at least 50 OOF rows) above 'likely' more than 4%; OOF 'very likely' TPR at
   least 5%.

All must hold. Afterwards, whichever way it goes, the attack benchmark (decision 009) and the evaluation sets are
scored with the candidate and reported; they are not used to decide.

## Outcome (recorded 2026-12-03, from the OOF view only; `scripts/decision_check_robust.py`)

B V1 and B V2 (separate processes) are identical. Against the score-only baseline B Z1:

| criterion | B Z1 | B V1 | met |
|---|---|---|---|
| 1. clean OOF AUROC >= Z1 - 0.002 | 0.9413 | 0.9389 | **no** (-0.0023) |
| 2. para_qwen4b AI 'likely' TPR >= Z1 + 10 points | 71.2% | 64.8% | **no** |
| 3. typo3 / synonym15 AI 'likely' TPR >= Z1 - 1 point | 48.4% / 35.9% | 48.4% / 39.8% | yes |
| 4. 'likely' FPR: original humans <= 1.0%, typo3 / synonym15 humans <= 1.5% | 0.55%; 0.22% / 0.11% | 0.41%; 0.20% / 0.18% | yes |
| 5. worst human subset <= 4%; 'very likely' TPR >= 5% | 2.0%; 28.4% | 3.4% (student lab reports); 27.3% | yes |

**Not adopted.** Training on the attacked rows made the meta-model use 223 boosting rounds instead of 104 and moved
its scores: its 1% threshold rose from 3.60 (set by school essays) to 5.33 (set by student writing), so at its own thresholds
it flags fewer AI rows, attacked or not (held-out view: 69.3% 'likely' at 0.21% FPR against 80.2% at 0.84%; held-out
AUROC 0.9863 against 0.9862). Adversarial examples did not make the stack's inputs carry signal that the attacks
remove, which is the limitation decision 011 was written for.

**The score-only check did not come out exact.** B Z1 reproduces B r3's shipped model exactly (identical test,
held-out and mixed scores) but not all of its out-of-fold scores: the 6,456 rows of fold 0 differ (mean |difference|
0.044 in logit), and the early-stopping estimate of that fold is 190 rounds instead of 204. Cause, checked: the
learned features (probe outputs) differ by up to about 2e-6 depending on how many rows are scored together (here
the augmented rows make each fold's batch larger), and such differences can flip a tree split. B Z1 and B V1 run the
same code with the same batches, so their comparison is like for like, and the outcome does not hinge on it (the
paraphrase criterion misses by 16 points). Scoring the learned features in fixed-size blocks would remove the
effect; not done here, so as not to change the baseline in the middle of decisions 010 and 011.

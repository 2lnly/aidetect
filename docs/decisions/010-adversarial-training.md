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

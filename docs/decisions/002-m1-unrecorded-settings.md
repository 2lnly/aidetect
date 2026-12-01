# 002: Settings the first build did not record (M1)

Written 2026-12-01, before any data was downloaded or any model trained. REBUILD.md §5 ("Not recorded: choose each
before it is first needed and write it down") lists the gaps. This file fixes the rebuild's choice for each one
that the detector package needs. None of them was chosen by looking at any result. Any later change gets its own
decision file with OOF-only criteria.

## Reader passes (detector/scorer.py)

| item | choice |
|---|---|
| Device, dtype | CUDA, float32, TF32 off (docs/ENVIRONMENT.md). Recorded in every feature file and bundle. |
| Document prefix | Each chunk is preceded by `<|endoftext|>` (Qwen3 has no BOS), so every chunk token is predicted. Hidden states are pooled over the chunk tokens only. |
| 4 hidden layers | `hidden_states` indices round(L/4), round(L/2), round(3L/4), L. For both Qwen3 models (L = 28): 7, 14, 21, 28 (28 is the final-norm output). |
| 32 sampled-token log-probs | At each position, 32 tokens drawn with replacement from the sampling model A's next-token distribution, scored by B, for all four (A, B) pairs (draws shared between the two B's of one A). Draws use inverse-CDF sampling: uniforms from a CPU generator seeded by crc32 of the chunk text, searched in a float64 cumulative distribution (changed during M4 preparation, before any metric was seen: GPU multinomial draws depended on batch composition). About 0.3% of draws still differ between batch sizes 1 and 16 because GPU kernels round differently; the sampled-feature values move by a few per cent at most and chunk logits did not change measurably. The k-th draws over all positions form the k-th sampled sequence (conditional sampling as in sampling-based Fast-DetectGPT). |
| Assistant context | The observer scores the chunk's tokens after the Qwen3 chat template for one user turn, "Write a text.", with `enable_thinking=False` (an empty think block). The chunk is tokenised on its own and appended, so its token ids match the plain pass exactly. |

## Features (detector/features.py)

- **zs**: as listed in REBUILD.md §5.5, plus the log-probability spread. Definitions:
  - Binoculars: `binoc_OP = mean(-log P(x)) / mean(-sum_v O(v) log P(v))` (performer perplexity over the observer→performer cross-perplexity, as in the Binoculars code), and the mirror `binoc_PO`.
  - Fast-DetectGPT analytic, all 4 (A, B): `(sum_t log B(x_t) - sum_t mu_AB) / sqrt(sum_t (s2_AB - mu_AB^2))`.
  - Sampling form: the same with the 32 sampled sequences' totals; and the share of sampled tokens the observed token beats.
  - Curvature quantiles: quantiles 10/25/50/75/90 of the per-token z = (log B(x_t) - mu_AB) / sd_AB.
  - Lastde-style score: mean log-likelihood over the mean multiscale diversity entropy (scales 1-4 by moving average, embedding dimension 3, 10 cosine bins); Lastde++: the text's Lastde standardised against the 32 sampled sequences' Lastde, for all 4 (A, B). This follows the paper's construction from memory, not its code, so it is "Lastde-style".
  - DivEye: mean, sd, skew and kurtosis of surprisal; of its first difference; sd and histogram entropy of the second difference.
  - Spectral: autocorrelation of standardised surprisal at lags 1, 2, 3, 5, 8; FFT power share in the low (first 10%), mid and high halves; spectral flatness and centroid.
- **aux**: per-token gain = assistant-context log p − plain log p (observer): mean, median, sd, q10, q90, share > 0, mean of the first 16 tokens and of the rest; assistant-context log-likelihood and log-rank; log-rank gain.
- **sty**: sentence-length burstiness, lexical diversity (TTR of the first 100 words, MATTR-50, hapax share, Yule's K), word length, punctuation rates, typography (curly-quote share, em/en dashes, spaced and double hyphens, non-ASCII share, double spaces, bullet characters, Oxford comma), formatting (bullets, markdown headings, bold, colon lines, short lines, paragraphs and lines per 100 words, paragraph-length CV), 64 function-word rates, sloppiness markers (lower-case "i", lower-case sentence starts, spacing errors, repeated punctuation, doubled words, all-caps words, contractions, text-speak, digits).
- **LLM-vocabulary lexicons** in `sty`: REBUILD.md suggests compiling them from training data. The rebuild instead uses a **fixed list chosen before any data was seen**: words and phrases whose use rose sharply with chat models in published excess-vocabulary studies (e.g. Kobak et al. 2024-25), split into rarer and common markers (`LLM_RARE`, `LLM_COMMON`, `LLM_PHRASES` in features.py). A fixed list cannot leak test data. The data-driven counterpart is the cross-fitted `lex` group.
- **Typography features**: in `sty` (names `sty.typo_*`). NFKC turns "…" into "...", so ellipsis typography is not visible after normalisation; this is the same at training and inference.

## Learned features and meta-model (detector/model.py)

| item | choice |
|---|---|
| `lex` | Smoothed log-odds of each word's document frequency in AI vs human training rows (rows weighted by the training weights; pseudo-count one average row), words in ≥ 5 rows, the 5,000 with the largest abs(log-odds) × log(df). Features: mean log-odds of the text's words, sum / sqrt(n), shares of words with log-odds > 1 and < −1. Cross-fitted over the family folds. |
| Probes | One per pooled layer (8 keys: O7, O14, O21, O28, P7, P14, P21, P28). StandardScaler + L2 logistic regression (lbfgs), C from {0.003, 0.03, 0.3} by inner leave-one-fold-out over up to 3 of the training part's folds (weighted log-loss). `probe`: every row; `mprobe`: humans + AI rows of `MODERN_SOURCES`. Cross-fitted: each training row's value comes from probes fitted without its fold. |
| LightGBM | objective binary, learning_rate 0.05, num_leaves 31, min_child_samples 20, colsample_bytree 0.5 (the recorded "colsample 0.5"), subsample 1.0, deterministic, seed 0, 16 threads. Rounds: in each outer fold, early stopping (patience 100, max 3,000, weighted log-loss) on the next fold inside the training part; the median of the five is used for every fold model and for the final model. (Corrected in M4: the first version refit each fold with its own number of rounds, 45-229, while the shipped model used the median, so the OOF scores and the thresholds fitted on them were on a different scale from the shipped model; it showed as test scores that never reached the 'likely' threshold. The fix is the only scale-consistent reading of this setting, not a choice among alternatives; the superseded reports are kept in results/reports/superseded/.) |
| OOF stacking | As in the recovered `fit_eval`: L1 features out of fold, then OOF meta scores from fold models trained on the other folds' OOF L1 features; the shipped meta-model is trained on all OOF L1 features and applied to L1 features from L1 models fitted on all training rows. |
| `balanced_weights` | Equal total weight per class; within a class each CV family gets equal mass, shared by its rows, and no row may weigh more than 10× its class's mean row weight (clipped at that level, then renormalised). Weights sum to the number of rows. |
| Calibration | Platt, `LogisticRegression(C=1e4, max_iter=1000)` on OOF meta scores with the training weights (recovered). |
| Document score | Token-weighted mean of chunk logits (recovered). `frac_chunks_flagged` = share of chunks above the "possibly" (5%) threshold. |
| Sentence window model | Windows of 3 consecutive sentences of a chunk (fewer if the chunk has fewer), 10 features (observer and performer log-likelihood and entropy, Binoculars, mean per-token z for OP and PP, observer log-rank, assistant gain, log length); standardised logistic regression (C = 1) trained on every training chunk's windows with label = row label and weight = row weight / number of windows. A sentence's local P(AI) is the mean over the windows containing it. |
| Explanation | LightGBM `pred_contrib=True` (TreeSHAP) per chunk, token-weighted over chunks; the 12 largest by absolute value. |

## Text processing (detector/normalize.py, prose.py, chunking.py)

- Normalisation: odd spaces (U+2000-U+200A, U+205F, U+3000, U+1680) are counted as evasion; U+00A0 and U+202F are replaced silently (common in genuine text). `evasion_suspected` = any zero-width character inside a word, any look-alike letter inside a Latin word, or 3+ odd spaces. Flags are reported, not used in the score.
- Prose filter: line-based heuristics (tables, code, equations, reference entries), code fences, a reference-section heading (everything after it is a reference), and a repeated line of 5+ words. Headings and captions count as prose. A prose block of under 10 words between non-prose lines (for example text between code lines) is a fragment: not scored and not counted towards the 50-word rule, unless it is the text's only block. Found in the M1 smoke test, where a docstring's code examples cut its prose into 17 chunks.
- Chunking: sentence units (terminal punctuation or newline), greedy packing to ≤ 256 tokens; a chunk ends at the last paragraph end inside it when that keeps at least half the limit; a last chunk under 64 tokens is rebalanced with the one before it.

## Corpus-builder constants (fixed now, used from M2)

| item | choice |
|---|---|
| `h` | `zlib.crc32(s.encode("utf-8"))` (`detector.textutil.h`) |
| Hash split | test when `h(text[:200]) % 4 == 0`, else train; the same rule for ELLIPSE |
| `MAX_TOKENS`, `MIN_WORDS` | 256 tokens (as at inference); 50 words of prose (the abstention rule) |
| Shingles | lower-cased `\w+` tokens, 8-word windows, crc32 (`detector.textutil.shingles`) |

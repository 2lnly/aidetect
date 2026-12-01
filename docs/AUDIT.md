# M6 audit: model B r1 (`fe7f223ad4b900ac`)

The audit REBUILD.md §8.8 asks for, over the five areas of the first build's 2026-11-07 audit (FACTS §6):
contamination, per-model detection, generalisation, test-set reuse, and models and tools. It covers the bundle whose
M5 results and parity verdict are reported (B r1, trained with the data audit `data/processed/audit_B_r1.json`).

## Method

1. `scripts/audit_m6.py` computed every number from cached results only (no model was loaded) and wrote them as
   numbered claims (`results/audit/claims__fe7f223ad4b900ac.md`, numbers in `results/audit/m6__fe7f223ad4b900ac.json`).
2. An independent verifier (a separate agent that was given the claims and the data locations, not the audit code)
   recomputed every claim with its own scripts (`results/audit/verify/`). Round 1: 11 of 16 claims confirmed, 5
   corrected, none refuted or unverifiable, plus 6 findings the claims missed.
3. The corrections were applied to the audit code (the claims were renumbered C1-C18 and two were added), and the
   verifier re-checked every changed claim (round 2, below).

## Findings

**Contamination.**
- The held-out chunk view is clean: no test row shares 10 or more 8-word shingles with a training row, and without
  the 195 test rows that share 3 or more, the held-out AUROC is 0.9833 instead of 0.9834 (C2, C3). No splitting unit
  has rows in both train and test (C4).
- Training held copies of evaluation documents: 27 human training rows have at least half of their shingles in one
  evaluation document (C5). 13 of them are Liang et al.'s TOEFL essays, redistributed by the training family
  truth-mirror (`nonnative.test`), which are in both the bias and the slop sets. B r1's results are reported with
  and without overlapping documents, and no human 'likely' rate changes; decision 006 removes these rows from the
  next model.
- Kaggle: 1,429 of 3,709 essays share 3 or more shingles with training rows (quotations of the assignment's source
  articles; DAIGT training rows on the same prompts). Without them the AUROC is 0.812 (0.851 with) and the AI 'likely'
  rate 16.5% (28.2%): the clean numbers are the fairer ones (C1).
- GEDE is close to in-distribution: other GEDE questions and the same two generators are training rows (C8).
- Sets that share documents are not independent evidence: every slop human essay and most of its mixed ones are
  copies of bias documents (C6), so criterion 2 of the parity verdict counts that material twice; 14 ELLIPSE and
  PERSUADE essays are the same texts.

**Per-model detection (C8).** Small samples (27-69 documents per model, about ±10-15 points).
- Strong on unmodified current chat models, including ones with no same-model training rows: SlopBench's six 2026
  models 96-100% 'likely' (0-1 training rows each), Russell's Claude and GPT-4o articles 93-95%, bench2026's Claude
  3.7 / Sonnet 4 / Sonnet 4.5 and Grok 4 86-93%.
- Weaker: bench2026's o3 (54.8%) and Kimi K2 (47.5%); Russell's o1-pro articles including the evasion-prompted
  half (70.0%); GPT-4 imitating students on Kaggle (72.1%; 87.5% on clean essays).
- Weakest: base (not instruction-tuned) PaLM 2 and Gemini 1.0 models writing few-shot like students on Kaggle (0-0.6%
  'likely', AUROC 0.59-0.87); small open models doing the same (few-shot set, 6.7-53.1%); complete IB documents
  written by Claude (fullia, 0-10% 'likely' on 29 documents); and the project's own Claude texts (29.4%). All of
  these are texts written to look like a particular student's work.
- The 'very likely' tier never fires: 0 of 10,657 evaluation documents (highest document logit 3.459, threshold
  3.563; C7). The cause was mislabelled training rows (decision 005); after the fix (B r3) the tier catches 29.4% of
  AI rows out of fold.

**Generalisation.**
- Out-of-fold 'likely' rates are lower than held-out ones for most vendors (C9). Out of fold, a whole dataset family
  is unseen, which is harder than the held-out families, so held-out > OOF is not by itself a sign of overfitting.
- Model A (no 2025-26 frontier training rows) vs B (C10): the frontier rows raise held-out 'likely' on every frontier
  family (e.g. Pangram's set 54.2% -> 85.8%, the 2026 benchmark 55.0% -> 79.9%) and on the project's Claude batches,
  with small false-positive costs: 2.7% of Russell's human articles, 1.4% of Liang's human texts, and 5 of 20 humans
  of the small hsnmzhrr set (A: 1 of 20).
- The project's held-out Claude batches hold out prompts and batches, not models: the four Claude 5.x models have
  796-1,401 training rows each (C8). The rebuild has no held-out test of an unseen Claude model.
- The two B runs are bit-identical (C11), so repeating a run measures no run-to-run variance.

**Test-set reuse.**
- All 18 evaluation caches of the reported results come from this one bundle (C12).
- The parity criteria (decision 001) were committed 80 minutes before the first training report (C14).
- Held-out views exist for 10 training runs (C13): a smoke run, the three superseded per-fold-rounds runs, A r1, B r1,
  B r2, and the later decision-005/006 runs. The only change made after a held-out view existed and before M5 was
  the per-fold-rounds scale fix (decision 002), a bug fix.
- **Disclosed:** decisions 005 and 006 were written after the M5 results of the bias, humdet and bench2026 sets (and,
  for 006, slop and persuade) had been computed (C14). Their evidence is score-free: an upstream provenance check of
  RaidarLLMDetect, found through the per-subset OOF check, and a text-copy check of the training rows, found through
  the contamination check. Neither decision chose a threshold or setting from an evaluation result, and both were
  adopted unconditionally.

**Models and tools (C15-C18).** The reader models and baselines are pinned to recorded revisions; every baseline
cache is complete, its ids equal the frozen ids, and every text hash matches. The bundle uses 62 boosting rounds
(per-fold early stopping 45-229).

## What changed because of the audit

- Decisions 005 and 006 (mislabelled rows, evaluation copies) are applied in models B r3/r4 and A r2.
- The audit's model-name and vendor rules were corrected (alias table; EleutherAI, Google flan-t5 and Meta OPT are
  no longer counted as OpenAI or "other").
- Open: a held-out test of a Claude model that has no training rows, and test text from current Gemini models
  (REBUILD.md §10 items 1-2, which need paid API calls and the user's approval).

## Independent verification

The verifier worked from the claims and the data, not the audit code, and wrote its scripts and results to
`results/audit/verify/` (ids and counts only).

**Round 1** (`verdicts.md`; claims numbered C1-C16 then): 11 confirmed, 5 corrected, 0 refuted, 0 unverifiable.

| round-1 claim | verdict | correction | now |
|---|---|---|---|
| C1 contamination by set | corrected | the "largest share in one row" and ">= 30%" columns held the share of a document's shingles found anywhere in training; in one row: ib 0.591 -> 0.23, kaggle 0.338 -> 0.182, and ">= 30%" ib 1 -> 0, kaggle 1 -> 0 | C1 shows both |
| C5 training copies of evaluation documents | corrected | the 13 truth-mirror rows copy documents that are in both bias and slop ("bias 9 / slop 4" was a tie-break) | C5 |
| C6 per-model table | corrected | the model-name rule missed aliases (ChatGPT / GPT-3.5 1,772 rows, not 150; GPT-4 347, not 310, with GPT-4 Turbo apart; llama-3.2-3b 1, not 0) and joined size suffixes (llama-3.3.70b) | C8, with an alias table |
| C11 runs with held-out views | corrected | omitted the smoke run (fingerprint 34170f58e9da4ea9, held-out AUROC 0.9779) | C13 |
| C12 order of decisions and results | corrected | first-commit times are not when results existed: the bias, humdet and bench2026 results of B r1 existed before decision 005, and slop and persuade too before decision 006 | C14, with file times; disclosed in the findings |
| C2-C4, C7-C10, C13-C16 | confirmed | caveats: the vendor rule counted GPT-J/Neo as OpenAI (C7; fixed); the project's held-out Claude batches share their generators with training (C8); identical repeat runs measure no variance (C9); 59 `opus_paraphrase` test rows paraphrase training rows, as documented (C4) | |

Additional findings of round 1, and what was done: slop and bias share their human documents (now C6); several
sets are in-distribution or overlap training, and the per-model table hid it (a 'likely, clean' column was added to
C8); decision 005's mislabelled RaidarLLMDetect rows were in B r1's training and caused 31 of its 58 out-of-fold
human 'likely' false positives (decision 005, before this audit); the 'very likely' tier never fires (now C7); the
name and vendor rules misassigned models (fixed); the held-out view was looked at more often than the claims said
(C13, C14).

**Round 2** (`verdicts_round2.md`): the 10 changed or new claims (C1, C5-C9, C12-C14, C16) re-checked: 10
confirmed, no mismatch. Remaining approximations, each affecting at most 4 rows: `deepseek-chat` is kept apart from
`deepseek-chat-v3`/`v3.1`, `kimi-k2-thinking` is merged into `kimi-k2`, Russell's "claude" is unversioned, and the
vendor rule counts `optimus-alpha` as Meta, `mgpt` as OpenAI and `mpt` as other. C12's count of caches by
fingerprint grows while model B r3 is being evaluated (7 B r3 caches when it was checked).

## The claims (bundle `fe7f223ad4b900ac`, run B_r1, data audit `data/processed/audit_B_r1.json`)

Computed by `scripts/audit_m6.py` from cached results only (30079 corpus rows after the 58 audit exclusions). Numbers are in `results/audit/m6__fe7f223ad4b900ac.json`.

### Area 1: Contamination

#### C1. Evaluation documents sharing 8-word shingles with training rows

'shared' = 8-word shingles a document shares with its best-matching training row; 'anywhere' = the share of the document's shingles found in any training row; 'one row' = the share found in its best-matching row.

| set | docs | >= 3 shared | >= 10 shared | >= 30% anywhere / in one row | largest share anywhere / in one row | AUROC all / clean | human 'likely' all / clean | AI 'likely' all / clean |
|---|---|---|---|---|---|---|---|---|
| asap_claude | 48 | 0 | 0 | 0 / 0 | 0.007 / 0.006 | – / – | – / – | 45.8% (n 48) / 45.8% (n 48) |
| asap_human | 1000 | 1 | 0 | 0 / 0 | 0.011 / 0.011 | – / – | 0.0% (n 983) / 0.0% (n 982) | – / – |
| bench2026 | 1000 | 7 | 1 | 0 / 0 | 0.089 / 0.071 | 0.9964 / 0.9964 | 0.0% (n 489) / 0.0% (n 487) | 77.4% (n 499) / 77.1% (n 494) |
| bias | 925 | 30 | 18 | 16 / 16 | 1.0 / 1.0 | 0.9932 / 0.9934 | 0.3% (n 393) / 0.3% (n 374) | 79.0% (n 352) / 79.0% (n 343) |
| ellipse | 600 | 0 | 0 | 0 / 0 | 0.018 / 0.012 | – / – | 0.0% (n 600) / 0.0% (n 600) | – / – |
| famous | 6 | 0 | 0 | 0 / 0 | 0.0 / 0.0 | – / – | 0.0% (n 6) / 0.0% (n 6) | – / – |
| fewshot | 186 | 18 | 1 | 0 / 0 | 0.033 / 0.033 | – / – | – / – | 22.6% (n 186) / 20.2% (n 168) |
| fullia | 29 | 4 | 0 | 0 / 0 | 0.003 / 0.002 | – / – | – / – | 3.4% (n 29) / 4.0% (n 25) |
| gedecmp | 529 | 51 | 12 | 3 / 3 | 0.717 / 0.717 | 0.9997 / 0.9997 | 0.0% (n 55) / 0.0% (n 47) | 77.8% (n 284) / 75.7% (n 251) |
| humdet | 300 | 0 | 0 | 0 / 0 | 0.007 / 0.004 | 0.9975 / 0.9975 | 0.0% (n 150) / 0.0% (n 150) | 84.7% (n 150) / 84.7% (n 150) |
| ib | 177 | 4 | 1 | 1 / 0 | 0.591 / 0.23 | – / – | 0.0% (n 128) / 0.0% (n 125) | – / – |
| kaggle | 3709 | 1429 | 504 | 1 / 0 | 0.338 / 0.182 | 0.8514 / 0.8116 | 0.0% (n 1500) / 0.0% (n 811) | 28.2% (n 2209) / 16.5% (n 1469) |
| mixed | 24 | 3 | 1 | 0 / 0 | 0.037 / 0.037 | – / – | – / – | – / – |
| own | 34 | 2 | 0 | 0 / 0 | 0.017 / 0.017 | – / – | – / – | 29.4% (n 34) / 31.2% (n 32) |
| persuade | 1000 | 55 | 23 | 4 / 4 | 0.68 / 0.68 | – / – | 0.0% (n 1000) / 0.0% (n 945) | – / – |
| slop | 811 | 35 | 25 | 22 / 22 | 1.0 / 1.0 | 0.9993 / 0.9993 | 0.4% (n 249) / 0.4% (n 230) | 97.8% (n 361) / 97.7% (n 355) |
| splice | 200 | 38 | 8 | 2 / 2 | 0.379 / 0.379 | – / – | – / – | – / – |
| textbook | 79 | 0 | 0 | 0 / 0 | 0.005 / 0.002 | – / – | 0.0% (n 79) / 0.0% (n 79) | – / – |

#### C2. Test rows (chunks) against training rows

Of 8217 test rows, 195 share >= 3 shingles with a training row, 0 share >= 10 and 0 have >= 20% of their shingles in one training row.

#### C3. Held-out view with and without test rows sharing >= 3 shingles

- held_out_all: n 4883, AUROC 0.9834, 'likely' TPR 71.4% (n 3456), FPR 1.0% (n 1427)
- held_out_without_ge3: n 4830, AUROC 0.9833, 'likely' TPR 71.4% (n 3408), FPR 1.0% (n 1422)

#### C4. Splitting units

Splitting units with rows in both train and test: 0.

#### C5. Training rows that copy an evaluation document (>= 50% of the row's shingles in one document)

27 training rows, against 10657 documents of the frozen evaluation sets (a row whose best match is tied between sets is listed under all of them):

- truth-mirror | nonnative.test | label 0 -> bias + slop: 13
- LLM-DetectAIve | samples | label 0 -> persuade: 4
- student_academic | essay | label 0 -> IB document 053: 3
- LLM-AI-Generated-Text-Detection | train_v2_drcat_02 | label 0 -> splice: 2
- truth-mirror | essay.test | label 0 -> persuade: 1
- ghostbuster-data | other/bawe | label 0 -> gedecmp: 1
- OUTFOX | test | label 0 -> splice: 1
- LLM-AI-Generated-Text-Detection | train_v2_drcat_02 | label 0 -> gedecmp: 1
- ELLIPSE-Corpus | train | label 0 -> gedecmp: 1

#### C6. Evaluation sets that share documents (>= 50% of a document's shingles in one document of another set)

- slop -> bias: 375
- bias -> slop: 340
- ellipse -> persuade: 14
- persuade -> ellipse: 14

#### C7. The 'very likely' tier on whole documents

0 of 10657 evaluation documents are 'very likely AI-generated'; the highest document logit is 3.459 (threshold 3.56345).

### Area 2: Per-model detection (whole documents, default thresholds)

#### C8. Detection by generator; same-model training rows by normalised model name

Model names follow `norm_model` and its alias table in `scripts/audit_m6.py` (approximate: Kaggle's PaLM/Gemini labels have no exact training counterpart). 'clean' = documents sharing < 3 shingles with training rows. The last column names the source of most same-model training rows.

| set | generator | normalised | vendor | n | likely | likely, clean | possibly | AUROC vs the set's humans (n) | same-model training rows (top source) |
|---|---|---|---|---|---|---|---|---|---|
| asap_claude | claude-fable-5-2 | claude-fable-5.2 | Anthropic | 12 | 41.7% (n 12) | 41.7% (n 12) | 83.3% (n 12) | 0.9999 (983) | 1286 (claude_gen 1197) |
| asap_claude | claude-haiku-5-5 | claude-haiku-5.5 | Anthropic | 12 | 50.0% (n 12) | 50.0% (n 12) | 91.7% (n 12) | 1.0000 (983) | 796 (claude_gen 695) |
| asap_claude | claude-opus-5-5 | claude-opus-5.5 | Anthropic | 12 | 50.0% (n 12) | 50.0% (n 12) | 91.7% (n 12) | 1.0000 (983) | 1401 (claude_gen 1320) |
| asap_claude | claude-sonnet-5-5 | claude-sonnet-5.5 | Anthropic | 12 | 41.7% (n 12) | 41.7% (n 12) | 91.7% (n 12) | 1.0000 (983) | 1212 (claude_gen 1057) |
| bench2026 | claude-3-5-sonnet-20241022 | claude-3-5-sonnet | Anthropic | 27 | 77.8% (n 27) | 76.9% (n 26) | 96.3% (n 27) | 0.9986 (489) | 30 (truth-mirror 28) |
| bench2026 | claude-3-7-sonnet-20250219 | claude-3-7-sonnet | Anthropic | 42 | 92.9% (n 42) | 92.9% (n 42) | 100.0% (n 42) | 0.9999 (489) | 102 (frontier 102) |
| bench2026 | claude-sonnet-4-20250514 | claude-sonnet-4 | Anthropic | 46 | 87.0% (n 46) | 86.7% (n 45) | 97.8% (n 46) | 0.9991 (489) | 2 (frontier 2) |
| bench2026 | claude-sonnet-4-5-20250929 | claude-sonnet-4.5 | Anthropic | 36 | 86.1% (n 36) | 86.1% (n 36) | 100.0% (n 36) | 0.9992 (489) | 2 (frontier 2) |
| bench2026 | deepseek-chat | deepseek-chat | DeepSeek | 42 | 76.2% (n 42) | 76.2% (n 42) | 97.6% (n 42) | 0.9984 (489) | 0 |
| bench2026 | gpt-3.5-turbo-0613 | gpt-3.5-turbo | OpenAI | 46 | 87.0% (n 46) | 86.7% (n 45) | 100.0% (n 46) | 0.9991 (489) | 1772 (OUTFOX 323) |
| bench2026 | gpt-4.1 | gpt-4.1 | OpenAI | 42 | 76.2% (n 42) | 76.2% (n 42) | 88.1% (n 42) | 0.9962 (489) | 2 (frontier 2) |
| bench2026 | gpt-4o | gpt-4o | OpenAI | 36 | 80.6% (n 36) | 80.6% (n 36) | 100.0% (n 36) | 0.9986 (489) | 70 (truth-mirror 30) |
| bench2026 | gpt-5-chat-latest | gpt-5-chat | OpenAI | 34 | 73.5% (n 34) | 73.5% (n 34) | 100.0% (n 34) | 0.9982 (489) | 0 |
| bench2026 | gpt-5-mini | gpt-5-mini | OpenAI | 31 | 80.6% (n 31) | 80.6% (n 31) | 96.8% (n 31) | 0.9979 (489) | 2 (frontier 2) |
| bench2026 | grok-4 | grok-4 | xAI | 35 | 85.7% (n 35) | 85.3% (n 34) | 100.0% (n 35) | 0.9988 (489) | 0 |
| bench2026 | kimi-k2-0905-preview | kimi-k2 | Moonshot | 40 | 47.5% (n 40) | 46.2% (n 39) | 75.0% (n 40) | 0.9823 (489) | 2 (frontier 2) |
| bench2026 | o3 | o3 | OpenAI | 42 | 54.8% (n 42) | 54.8% (n 42) | 90.5% (n 42) | 0.9889 (489) | 1 (frontier 1) |
| bias | ChatGPT-3.5 | gpt-3.5-turbo | OpenAI | 207 | 90.8% (n 207) | 91.0% (n 200) | 100.0% (n 207) | 0.9992 (393) | 1772 (OUTFOX 323) |
| bias | GPT-4 | gpt-4 | OpenAI | 145 | 62.1% (n 145) | 62.2% (n 143) | 89.7% (n 145) | 0.9847 (393) | 347 (LLM-AI-Generated-Text-Detection 61) |
| fewshot | granite4.1-3b | granite4.1-3b | other | 45 | 6.7% (n 45) | 4.9% (n 41) | 33.3% (n 45) | 0.9698 (1000) | 0 |
| fewshot | llama3.2-3b | llama-3.2-3b | Meta | 49 | 53.1% (n 49) | 48.8% (n 41) | 73.5% (n 49) | 0.9887 (1000) | 1 (frontier 1) |
| fewshot | qwen3.5-4b | qwen-3.5-4b | Alibaba | 44 | 13.6% (n 44) | 14.6% (n 41) | 54.5% (n 44) | 0.9853 (1000) | 0 |
| fewshot | smollm3-3b | smollm3-3b | other | 48 | 14.6% (n 48) | 13.3% (n 45) | 35.4% (n 48) | 0.9726 (1000) | 0 |
| fullia | claude-fable-5-2 | claude-fable-5.2 | Anthropic | 9 | 0.0% (n 9) | 0.0% (n 8) | 0.0% (n 9) | – (0) | 1286 (claude_gen 1197) |
| fullia | claude-haiku-5-5 | claude-haiku-5.5 | Anthropic | 10 | 10.0% (n 10) | 12.5% (n 8) | 80.0% (n 10) | – (0) | 796 (claude_gen 695) |
| fullia | claude-sonnet-5-5 | claude-sonnet-5.5 | Anthropic | 10 | 0.0% (n 10) | 0.0% (n 9) | 40.0% (n 10) | – (0) | 1212 (claude_gen 1057) |
| gedecmp | gpt-4o-mini-2024-07-18 | gpt-4o-mini | OpenAI | 184 | 66.3% (n 184) | 64.9% (n 171) | 94.0% (n 184) | 0.9996 (55) | 548 (Assessing-LLM-Text-Detection-in-Educational-Contexts 378) |
| gedecmp | llama-3.3-70b-instruct | llama-3.3-70b | Meta | 100 | 99.0% (n 100) | 98.8% (n 80) | 99.0% (n 100) | 1.0000 (55) | 388 (Assessing-LLM-Text-Detection-in-Educational-Contexts 356) |
| humdet | claude | claude | Anthropic | 30 | 93.3% (n 30) | 93.3% (n 30) | 100.0% (n 30) | 0.9998 (150) | 114 (LLM-AI-Generated-Text-Detection 57) |
| humdet | gpt-4o | gpt-4o | OpenAI | 60 | 95.0% (n 60) | 95.0% (n 60) | 100.0% (n 60) | 0.9992 (150) | 70 (truth-mirror 30) |
| humdet | o1-pro | o1-pro | OpenAI | 60 | 70.0% (n 60) | 70.0% (n 60) | 100.0% (n 60) | 0.9947 (150) | 0 |
| kaggle | Bard GLM | bard glm | Google | 104 | 87.5% (n 104) | 77.8% (n 27) | 92.3% (n 104) | 0.9850 (1500) | 0 |
| kaggle | Gemini 27B | gemini 27b | Google | 157 | 0.6% (n 157) | 0.8% (n 125) | 0.6% (n 157) | 0.8743 (1500) | 0 |
| kaggle | Gemini 68B | gemini 68b | Google | 368 | 0.0% (n 368) | 0.0% (n 283) | 0.0% (n 368) | 0.8609 (1500) | 0 |
| kaggle | Gemini LLMIT 27B | gemini llmit 27b | Google | 49 | 91.8% (n 49) | 90.5% (n 21) | 100.0% (n 49) | 1.0000 (1500) | 0 |
| kaggle | Gemini LLMIT 68B | gemini llmit 68b | Google | 67 | 77.6% (n 67) | 80.6% (n 36) | 92.5% (n 67) | 0.9807 (1500) | 0 |
| kaggle | LLMIT ULM 1B | llmit ulm 1b | Google | 140 | 17.1% (n 140) | 18.0% (n 128) | 42.9% (n 140) | 0.9788 (1500) | 0 |
| kaggle | LLMIT ULM 24B | llmit ulm 24b | Google | 177 | 85.3% (n 177) | 81.9% (n 83) | 97.7% (n 177) | 0.9999 (1500) | 0 |
| kaggle | LLMIT ULM 340B | llmit ulm 340b | Google | 399 | 45.9% (n 399) | 29.8% (n 205) | 57.9% (n 399) | 0.9292 (1500) | 0 |
| kaggle | ULM 24B | ulm 24b | Google | 336 | 0.0% (n 336) | 0.0% (n 277) | 0.0% (n 336) | 0.7113 (1500) | 0 |
| kaggle | ULM 340B | ulm 340b | Google | 308 | 0.0% (n 308) | 0.0% (n 260) | 0.0% (n 308) | 0.5904 (1500) | 0 |
| kaggle | chat-gpt | gpt-4 | OpenAI | 104 | 72.1% (n 104) | 87.5% (n 24) | 96.2% (n 104) | 0.9995 (1500) | 347 (LLM-AI-Generated-Text-Detection 61) |
| own | claude-opus-5-5 | claude-opus-5.5 | Anthropic | 34 | 29.4% (n 34) | 31.2% (n 32) | 85.3% (n 34) | – (0) | 1401 (claude_gen 1320) |
| slop | deepseek/deepseek-v4.1-flash | deepseek-v4.1-flash | DeepSeek | 58 | 96.6% (n 58) | 96.5% (n 57) | 100.0% (n 58) | 0.9990 (249) | 0 |
| slop | meta-llama/llama-4-maverick | llama-4-maverick | Meta | 55 | 98.2% (n 55) | 98.1% (n 53) | 100.0% (n 55) | 0.9999 (249) | 1 (frontier 1) |
| slop | mistralai/mistral-small-2603 | mistral-small | Mistral | 55 | 96.4% (n 55) | 96.4% (n 55) | 100.0% (n 55) | 0.9996 (249) | 0 |
| slop | openai/gpt-6-luna | gpt-6-luna | OpenAI | 67 | 100.0% (n 67) | 100.0% (n 64) | 100.0% (n 67) | 0.9998 (249) | 0 |
| slop | qwen/qwen3.8-flash | qwen-3.8-flash | Alibaba | 69 | 97.1% (n 69) | 97.1% (n 69) | 100.0% (n 69) | 0.9994 (249) | 0 |
| slop | z-ai/glm-5.3-flash | glm-5.3-flash | Zhipu | 57 | 98.2% (n 57) | 98.2% (n 57) | 98.2% (n 57) | 0.9980 (249) | 0 |

### Area 3: Generalisation

#### C9. AI chunks: 'likely' rate by vendor, out-of-fold vs held-out

| vendor | OOF | held-out |
|---|---|---|
| Alibaba | 70.0% (n 90) | 77.6% (n 76) |
| Anthropic | 51.6% (n 5435) | 66.5% (n 1792) |
| BigScience | 1.7% (n 58) | – |
| Cohere | 47.9% (n 119) | – |
| Databricks | 2.2% (n 46) | – |
| DeepSeek | 67.8% (n 59) | 72.8% (n 114) |
| EleutherAI | 0.0% (n 184) | – |
| Google | 31.9% (n 825) | 65.2% (n 135) |
| Meta | 65.0% (n 911) | 92.1% (n 127) |
| Microsoft | 0.0% (n 8) | – |
| Mistral | 76.7% (n 163) | 79.2% (n 48) |
| Moonshot | 68.4% (n 19) | 55.0% (n 40) |
| OpenAI | 52.4% (n 3829) | 78.5% (n 992) |
| TII | 53.4% (n 116) | – |
| Zhipu | 50.0% (n 64) | 50.0% (n 32) |
| other | 63.3% (n 139) | 62.0% (n 50) |
| xAI | 59.0% (n 39) | 84.0% (n 50) |

#### C10. Held-out families: model A (no 2025-26 frontier training rows) vs model B

| held-out family | n | AUROC A / B | 'likely' TPR A / B | FPR A / B |
|---|---|---|---|---|
| 2026-AI-DETECTOR-BENCHMARK | 919 | 0.9805 / 0.9926 | 55.0% (n 467) / 79.9% (n 467) | 0.0% (n 452) / 0.0% (n 452) |
| ChatGPT-Detector-Bias | 587 | 0.9965 / 0.9896 | 70.0% (n 300) / 79.3% (n 300) | 0.0% (n 287) / 1.4% (n 287) |
| ai-polished-text | 100 | – / – | – / – | 0.0% (n 100) / 0.0% (n 100) |
| chatgpt-student-essay-study | 270 | 0.9999 / 0.9988 | 78.3% (n 180) / 81.7% (n 180) | 0.0% (n 90) / 0.0% (n 90) |
| claude_gen:asap_fable | 37 | – / – | 24.3% (n 37) / 54.1% (n 37) | – / – |
| claude_gen:asap_haiku | 24 | – / – | 29.2% (n 24) / 66.7% (n 24) | – / – |
| claude_gen:asap_opus | 33 | – / – | 18.2% (n 33) / 54.5% (n 33) | – / – |
| claude_gen:asap_sonnet | 24 | – / – | 41.7% (n 24) / 54.2% (n 24) | – / – |
| claude_gen:e4_fable_test | 101 | – / – | 45.5% (n 101) / 76.2% (n 101) | – / – |
| claude_gen:e4_haiku_test | 76 | – / – | 68.4% (n 76) / 81.6% (n 76) | – / – |
| claude_gen:e4_opus_test | 111 | – / – | 52.3% (n 111) / 75.7% (n 111) | – / – |
| claude_gen:e4_sonnet_test | 88 | – / – | 70.5% (n 88) / 92.0% (n 88) | – / – |
| claude_gen:g5_fable_test | 225 | – / – | 16.9% (n 225) / 39.6% (n 225) | – / – |
| claude_gen:g5_haiku_test | 141 | – / – | 41.8% (n 141) / 72.3% (n 141) | – / – |
| claude_gen:g5_opus_test | 269 | – / – | 17.1% (n 269) / 43.5% (n 269) | – / – |
| claude_gen:g5_sonnet_test | 208 | – / – | 27.9% (n 208) / 70.7% (n 208) | – / – |
| claude_gen:redteam_r1_mixed_register | 24 | – / – | 79.2% (n 24) / 100.0% (n 24) | – / – |
| claude_gen:redteam_r1_narrative_frame | 22 | – / – | 27.3% (n 22) / 68.2% (n 22) | – / – |
| claude_gen:redteam_r1_outline_expand | 17 | – / – | 88.2% (n 17) / 94.1% (n 17) | – / – |
| claude_gen:redteam_r2_mixed_register | 20 | – / – | 55.0% (n 20) / 80.0% (n 20) | – / – |
| claude_gen:redteam_r2_narrative_frame | 29 | – / – | 72.4% (n 29) / 93.1% (n 29) | – / – |
| claude_gen:redteam_r2_outline_expand | 28 | – / – | 25.0% (n 28) / 64.3% (n 28) | – / – |
| frontier:HumanizerBench | 120 | – / – | 10.8% (n 120) / 42.5% (n 120) | – / – |
| frontier:HumanizerBench:seen | 202 | – / – | 20.8% (n 202) / – | – / – |
| frontier:fjc2005 | 341 | 0.9939 / 0.9981 | 56.1% (n 221) / 81.4% (n 221) | 0.0% (n 120) / 0.0% (n 120) |
| frontier:hsnmzhrr | 40 | 0.8150 / 0.7975 | 15.0% (n 20) / 70.0% (n 20) | 5.0% (n 20) / 25.0% (n 20) |
| frontier:pablocaeg | 429 | 0.9802 / 0.9799 | 44.6% (n 296) / 70.6% (n 296) | 0.0% (n 133) / 0.8% (n 133) |
| frontier:pangramlabs | 300 | 0.9926 / 0.9970 | 54.2% (n 225) / 85.8% (n 225) | 0.0% (n 75) / 0.0% (n 75) |
| human_detectors | 300 | 0.9767 / 0.9777 | 46.7% (n 150) / 79.3% (n 150) | 0.0% (n 150) / 2.7% (n 150) |

#### C11. Repeat runs

B r1 and B r2 (separate processes) give identical scores on 30079 of 30079 rows.

### Area 4: Test-set reuse

#### C12. Per-document caches by bundle fingerprint

{'fe7f223ad4b900ac': 18, '4f854e83055de7b9': 7}

#### C13. Training runs with held-out views

- `results/reports/A_r1.json`: fingerprint e48daac7761fa73f, held-out AUROC 0.9774
- `results/reports/A_r2.json`: fingerprint b96e92c921f5f4e5, held-out AUROC 0.9799
- `results/reports/B_r1.json`: fingerprint fe7f223ad4b900ac, held-out AUROC 0.9834
- `results/reports/B_r2.json`: fingerprint 0431f2e076f034f1, held-out AUROC 0.9834
- `results/reports/B_r3.json`: fingerprint 4f854e83055de7b9, held-out AUROC 0.9862
- `results/reports/B_r4.json`: fingerprint 4f01d72d258a6308, held-out AUROC 0.9862
- `results/reports/superseded/A_r1_per_fold_rounds.json`: fingerprint 7d1c4788738dd62d, held-out AUROC 0.9774
- `results/reports/superseded/B_r1_per_fold_rounds.json`: fingerprint 05de6355558769c3, held-out AUROC 0.9834
- `results/reports/superseded/B_r2_per_fold_rounds.json`: fingerprint a64aa24a936b2f01, held-out AUROC 0.9834
- `results/smoke/bundle_B_smoke/report.json`: fingerprint 34170f58e9da4ea9, held-out AUROC 0.9779
- `results/smoke/reports/B_smoke.json`: fingerprint 34170f58e9da4ea9, held-out AUROC 0.9779

#### C14. Order of decisions and results

First commit of each file:

- `docs/decisions/001-parity.md`: 2e15ad0 2026-12-01T13:30:19+08:00
- `docs/decisions/005-raidar-news-labels.md`: 1730c59 2026-12-01T15:07:36+08:00
- `docs/decisions/006-eval-copies-in-training.md`: 9f0234b 2026-12-01T15:12:41+08:00
- `docs/decisions/007-larger-reader-pair.md`: 0c09eaa 2026-12-01T15:52:28+08:00
- `results/reports/B_r1.json`: bf20619 2026-12-01T14:50:55+08:00
- `results/reports/A_r1.json`: bf20619 2026-12-01T14:50:55+08:00
- `results/eval/bias__fe7f223ad4b900ac.json`: 05a1757 2026-12-01T15:40:50+08:00

When each evaluation summary of this bundle was written (file time; the commit came later):

- bias: 2026-12-01T14:53:52+08:00
- humdet: 2026-12-01T14:57:31+08:00
- bench2026: 2026-12-01T15:05:10+08:00
- slop: 2026-12-01T15:07:42+08:00
- persuade: 2026-12-01T15:10:55+08:00
- ellipse: 2026-12-01T15:12:53+08:00
- asap_human: 2026-12-01T15:15:56+08:00
- asap_claude: 2026-12-01T15:16:15+08:00
- kaggle: 2026-12-01T15:27:55+08:00
- gedecmp: 2026-12-01T15:29:18+08:00
- ib: 2026-12-01T15:34:05+08:00
- textbook: 2026-12-01T15:34:56+08:00
- famous: 2026-12-01T15:35:08+08:00
- fullia: 2026-12-01T15:35:58+08:00
- own: 2026-12-01T15:36:14+08:00
- mixed: 2026-12-01T15:36:30+08:00
- splice: 2026-12-01T15:38:09+08:00
- fewshot: 2026-12-01T15:39:24+08:00

### Area 5: Models and tools

#### C15. Bundle and boosting rounds

Schema 3; meta-model rounds 62 (early-stopping rounds per fold [229, 45, 52, 156, 62]).

#### C16. Model provenance (data/raw/_provenance.tsv)

- `models/qwen3-0.6b`: https://huggingface.co/Qwen/Qwen3-0.6B @ c1899de289a0 (Apache-2.0)
- `models/qwen3-1.7b`: https://huggingface.co/Qwen/Qwen3-1.7B @ 70d244cc86cc (Apache-2.0)
- `models/baselines/desklib`: https://huggingface.co/desklib/ai-text-detector-v1.01 @ 5fdea974cd42 (MIT)
- `models/baselines/openai-roberta`: https://huggingface.co/openai-community/roberta-base-openai-detector @ 6cba99c003b7 (MIT)
- `models/fewshot/llama3.2-3b (deleted after generation)`: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct @ 0cb88a4f764b (Llama 3.2 Community License)
- `models/fewshot/granite4.1-3b (deleted after generation)`: https://huggingface.co/ibm-granite/granite-4.1-3b @ c0650403e44e (Apache-2.0)
- `models/fewshot/smollm3-3b (deleted after generation)`: https://huggingface.co/HuggingFaceTB/SmolLM3-3B @ a07cc9a04f16 (Apache-2.0)
- `models/fewshot/qwen3.5-4b (deleted after generation)`: https://huggingface.co/Qwen/Qwen3.5-4B @ 851bf6e806ef (Apache-2.0)
- `models/qwen3-4b`: https://huggingface.co/Qwen/Qwen3-4B @ 1cfa9a720891 (Apache-2.0)
- `models/qwen3-8b`: https://huggingface.co/Qwen/Qwen3-8B @ b968826d9c46 (Apache-2.0)

#### C17. Baseline caches

- `baseline_desklib__asap_claude.json`: revision 5fdea974cd42, complete True, 48 documents
- `baseline_desklib__asap_human.json`: revision 5fdea974cd42, complete True, 1000 documents
- `baseline_desklib__bench2026.json`: revision 5fdea974cd42, complete True, 1000 documents
- `baseline_desklib__bias.json`: revision 5fdea974cd42, complete True, 925 documents
- `baseline_desklib__ellipse.json`: revision 5fdea974cd42, complete True, 600 documents
- `baseline_desklib__fewshot.json`: revision 5fdea974cd42, complete True, 186 documents
- `baseline_desklib__gedecmp.json`: revision 5fdea974cd42, complete True, 529 documents
- `baseline_desklib__humdet.json`: revision 5fdea974cd42, complete True, 300 documents
- `baseline_desklib__kaggle.json`: revision 5fdea974cd42, complete True, 3709 documents
- `baseline_desklib__persuade.json`: revision 5fdea974cd42, complete True, 1000 documents
- `baseline_desklib__slop.json`: revision 5fdea974cd42, complete True, 811 documents
- `baseline_openai-roberta__asap_claude.json`: revision 6cba99c003b7, complete True, 48 documents
- `baseline_openai-roberta__asap_human.json`: revision 6cba99c003b7, complete True, 1000 documents
- `baseline_openai-roberta__bench2026.json`: revision 6cba99c003b7, complete True, 1000 documents
- `baseline_openai-roberta__bias.json`: revision 6cba99c003b7, complete True, 925 documents
- `baseline_openai-roberta__ellipse.json`: revision 6cba99c003b7, complete True, 600 documents
- `baseline_openai-roberta__fewshot.json`: revision 6cba99c003b7, complete True, 186 documents
- `baseline_openai-roberta__gedecmp.json`: revision 6cba99c003b7, complete True, 529 documents
- `baseline_openai-roberta__humdet.json`: revision 6cba99c003b7, complete True, 300 documents
- `baseline_openai-roberta__kaggle.json`: revision 6cba99c003b7, complete True, 3709 documents
- `baseline_openai-roberta__persuade.json`: revision 6cba99c003b7, complete True, 1000 documents
- `baseline_openai-roberta__slop.json`: revision 6cba99c003b7, complete True, 811 documents

#### C18. Locked versions

- lightgbm==4.7.0
- numpy==2.5.5
- scikit-learn==1.9.1
- torch==2.14.1+cu130
- transformers==5.24.1


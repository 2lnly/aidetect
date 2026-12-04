# aidetect

An AI-text detector for school essays and for text from current chat models (Claude, ChatGPT, Gemini, DeepSeek,
Grok, GLM, Llama). It reads a document, scores its prose with two small open language models, and gives a verdict
in four tiers with the false-positive rate each tier was set at.

**No detector is proof of AI use.** Do not use its output as the only basis for an academic-integrity decision.

This repository is the **rebuild** of a detector whose first version (October to November 2026) was lost before it
was ever pushed. The plan is [REBUILD.md](REBUILD.md); what survived of the first build is in [archive/](archive/).

## Status

| milestone | state |
|---|---|
| M0-M4: environment, `detector/` package, data, generated text, training | done |
| M5: evaluation, comparison with other detectors, parity verdict | done: [docs/RESULTS.md](docs/RESULTS.md), [docs/COMPARISON.md](docs/COMPARISON.md) |
| M6: audit with independent verification | done: [docs/AUDIT.md](docs/AUDIT.md) |
| M7+: improvements, one decision file each | in progress ([docs/decisions/](docs/decisions/)): 005 mislabelled rows and 006 training copies of evaluation documents (adopted: model B r3); 007 larger reader pair (not adopted); 008 learner-writing test sets (added); 009 attack benchmark (added); 010 adversarial training and 011 fine-tuned encoder (not adopted) |

## Results at a glance

Current model: B r3 (`4f854e83055de7b9`, trained after the data fixes of decisions 005 and 006), whole documents at
the default thresholds. Full tables, Wilson intervals and results without documents that overlap training text:
[docs/RESULTS.md](docs/RESULTS.md). The M5 model B r1 and its parity verdict: [docs/m5/](docs/m5/RESULTS_B_r1.md).

| set | human texts flagged 'likely' | AI texts flagged 'likely' (detected) | AUROC |
|---|---|---|---|
| PERSUADE 2.0 essays, grades 6-12 | 0 of 1,000 | – | – |
| ELLIPSE essays by English learners | 0 of 600 | – | – |
| Write & Improve learner texts (CEFR A-C) and LOCNESS native essays | 2 of 950 (both CEFR C) | – | – |
| Cambridge FCE exam answers (2000-2001) | 0 of 500 | – | – |
| ASAP essays, grades 7-10 / Claude essays on the same prompts | 0 of 983 | 66.7% of 48 | – |
| Kaggle competition test essays | 0 of 1,500 | 30.4% of 2,209 | 0.880 |
| Few-shot student imitations by small open models (vs PERSUADE) | – | 22.0% of 186 | 0.986 |
| Pre-ChatGPT IB coursework (anonymised) / textbook chapters | 0 of 128 / 0 of 79 | – | – |
| Liang et al. 2023 (TOEFL, US essays, abstracts vs ChatGPT) | 1 of 393 | 74.4% of 352 | 0.988 |
| SlopBench essays vs six 2026 models | 1 of 249 | 99.7% of 361 | 1.000 |
| Russell et al. 2025 news articles (GPT-4o, Claude, o1-pro) | 0 of 150 | 94.7% of 150 | 0.999 |
| 2026 AI Detector Benchmark web texts (ten 2023-25 models) | 0 of 489 | 88.0% of 499 | 0.998 |

- On held-out training-style chunks (dataset families no training row comes from): AUROC 0.9862, 79.7% of AI
  chunks 'likely' at a 0.84% false-positive rate.
- **Parity with the first build is not reached**: its held-out AUROC was 0.9949 and its Kaggle AUROC 0.919. Of the
  four criteria fixed in advance ([decision 001](docs/decisions/001-parity.md)), B r1 met none; B r3 meets the
  fourth ('likely' on the 2026 benchmark and Russell's articles) and still misses the held-out AUROC, the human
  'possibly' rates (Russell's human articles 10%, SlopBench and Liang 3-5%) and the Kaggle AUROC.
- Kaggle overlaps training text (1,423 of 3,709 essays share 8-word sequences with training rows, mostly quotations of
  the assignment's sources); without those essays our 'likely' rate on the AI essays is 18.5%.
- Compared on the same documents ([docs/COMPARISON.md](docs/COMPARISON.md)): Desklib v1.01 separates the Kaggle
  essays better (AUROC 0.974) but flags 8.5% of their human essays, 52.7% of Liang et al.'s TOEFL essays and 63.3% of
  Russell's human articles; the published GPTZero run flagged 51.6% of the TOEFL essays. Ours flags none of them as
  'likely' (9.9% of the TOEFL essays 'possibly'). On the learner sets Desklib flags 12.7% (W&I) and 4.8% (FCE).
- Weakest: text written to imitate a student (few-shot imitations, base PaLM 2 / Gemini 1.0 Kaggle essays, complete
  IB documents written by Claude). The audit of the M5 model: [docs/AUDIT.md](docs/AUDIT.md).
- **Evasion** ([docs/ROBUSTNESS.md](docs/ROBUSTNESS.md), [docs/ATTACKS.md](docs/ATTACKS.md)): on the same 613 AI
  documents, 'likely' stays at 86-97% under homoglyphs and zero-width characters, chat-model paraphrasing (once or
  three times, three model families), a humanizer prompt, back-translation, sentence shuffling and article deletion,
  with no human document flagged 'likely'. It drops to 74% with typos in 8% of words, 51% with synonyms for 30% of
  content words, and 43% with the DIPPER paraphraser (AUROC 0.957), the main remaining gap.

## Next steps

Need the owner's decision (REBUILD.md §10):
- **Test and training text from current top models** (items 1-3: a report-only set of current flagships, Gemini
  coverage, less Claude-heavy training). This needs paid API calls (the first build estimated about $80 for 300
  documents from each of about 31 models through OpenRouter; prices need re-checking) and a key set as an environment
  variable, never pasted into a chat.
- **RAID leaderboard**: submitting is a public pull request.

Can run locally, each with a decision file written first: a fine-tuned encoder as one more stack member (item 5),
more student-imitation text (item 6), and a new decision on the larger reader pair if wanted (decision 007 missed one
of its four criteria).

## Install

Linux with an NVIDIA GPU (scoring a 1,000-word document peaked at 10.5 GB of VRAM; the rebuild ran on a 96 GB card)
and Python 3.12 via
[uv](https://docs.astral.sh/uv/). Details: [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

```bash
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
uv pip install --python .venv/bin/python -e .
.venv/bin/python -I scripts/download_models.py        # Qwen3-0.6B and Qwen3-1.7B at pinned revisions
```

The trained model (`bundle/`) is not in git; it is rebuilt by the steps under "Reproduce".

## Use

```bash
# analyse files (.txt, .md, .pdf, .docx) or stdin
.venv/bin/python -m detector.cli essay.docx
.venv/bin/python -m detector.cli --explain --profile school_essay essay.txt
.venv/bin/python -m detector.cli --json - < essay.txt

# local web page on http://127.0.0.1:8642 (as a service reachable from your devices: docs/REMOTE.md)
.venv/bin/python -m detector.server --bundle bundle
```

```python
from detector.api import AIDetector
det = AIDetector("bundle")
res = det.analyze(text)              # verdict, prob_ai, logit, human_percentile, chunks, sentences, reliability, ...
```

- **Verdicts**: "very likely AI-generated" (above the threshold that 0.1% of human training texts exceed), "likely
  AI-generated" (1%), "possibly AI-generated / AI-assisted" (5%), "inconclusive (within the range of human
  writing)", "likely human-written", or "insufficient text" under 50 words of prose. Scores of texts under 150
  words come with a reliability note.
- **Profiles**: `default` thresholds also hold on pre-ChatGPT university coursework. `school_essay` is opt-in, for
  grade 6-12 and English-learner essays only: it catches more AI essays and flags more human writing outside that
  range. It is not meant for college, university or IB coursework.
- **Evasion**: zero-width characters, look-alike letters and odd spaces are normalised before scoring and reported.

## How it works

- **Reader models**: Qwen3-0.6B (observer) and Qwen3-1.7B (performer) score each chunk of up to 256 tokens of prose
  (tables, code, equations and reference lists are left out).
- **Features** (about 250 per chunk): zero-shot statistics (log-likelihood, log-rank, entropy, Binoculars both ways,
  Fast-DetectGPT analytic and sampled, curvature quantiles, Lastde-style, DivEye, spectral), the gain from an
  assistant chat context, stylometry and LLM-vocabulary features, a cross-fitted word lexicon, and logistic probes on
  pooled hidden states of both models.
- **Model**: a LightGBM stack trained with cross-validation by dataset family (28 families, 5 folds), so each
  out-of-fold score comes from a model that never saw that dataset; Platt calibration; thresholds set on out-of-fold
  scores of training humans, held by every reference set (all training humans, student writing, school essays).
- **Document score**: the token-weighted mean of chunk logits; sentence highlights come from a 3-sentence window model.

Every setting is in [docs/decisions/002-m1-unrecorded-settings.md](docs/decisions/002-m1-unrecorded-settings.md);
the data in [docs/DATA.md](docs/DATA.md) and [docs/decisions/003-corpus-design.md](docs/decisions/003-corpus-design.md).

## Reproduce

Each step is resumable and writes what it needs for the next. Downloaded data is untrusted: it goes into its own
directory under `data/raw/` and is only read by `python -I` (see [CLAUDE.md](CLAUDE.md)).

```bash
P=".venv/bin/python -I"
$P scripts/fetch_public.py                                   # public datasets -> data/raw/ (_provenance.tsv)
$P scripts/build_corpus.py --corpus public
$P scripts/build_corpus.py --corpus frontier
$P scripts/build_student.py                                  # needs the private student-writing collection
$P scripts/build_essays.py
for c in corpus_claude corpus_redteam corpus_extra corpus_essays_claude corpus_extra_essays; do
  $P scripts/build_gen_corpus.py --corpus $c; done           # committed Claude text in data/raw/claude_gen/
for s in persuade ellipse kaggle asap_human slop bias humdet bench2026 gedecmp ib fullia own asap_claude fewshot mixed splice; do
  $P scripts/build_eval_sets.py --set $s; done               # frozen id lists are committed: rebuilding checks them
$P scripts/build_textbook_eval.py; $P scripts/build_famous.py
$P scripts/audit_upstream.py; $P scripts/audit_corpus.py --rechunk; $P scripts/data_report.py
$P scripts/extract_features.py --corpora corpus_public,corpus_frontier,corpus_student,corpus_essays,corpus_claude,corpus_redteam,corpus_extra,corpus_essays_claude,corpus_extra_essays
$P scripts/train.py --model B --run-tag r1                   # -> results/bundle_B_r1/; copy it to bundle/
$P scripts/eval_docs.py --set persuade                       # one set per run, every set
$P scripts/run_baselines.py --det desklib --set persuade     # one detector and set per run
$P scripts/bench_compare.py; $P scripts/make_results.py; $P scripts/audit_m6.py
```

The IB and student-writing collections are documents by private people found on GitHub. They are referred to only
by anonymised names; their sources are in an ignored file (`data/raw/_private_sources.tsv`) and are not published.
Texts the project generated (Claude documents, red-team texts, few-shot imitations) are committed under
`data/raw/claude_gen/` and `data/raw/generated/` because they cannot be regenerated identically.

## Evaluation protocol

- Three views kept apart: out-of-fold (training data, family CV), in-distribution test, and held-out test (dataset
  families no training row comes from).
- Adoption criteria are written down before results are seen ([docs/decisions/](docs/decisions/)); design decisions
  use out-of-fold data only. Report-only sets are scored once per milestone, after the decisions.
- Evaluation id lists are frozen when a set is first built; every set is checked for 8-word-shingle overlap with
  training rows and reported with and without overlapping documents.
- Comparisons with other detectors use the same documents ([docs/COMPARISON.md](docs/COMPARISON.md)).

## Limitations

- Short texts (under 150 words) are unreliable; under 50 words there is no verdict.
- Text heavily edited by a person after generation, or human text polished by an AI, falls between the classes.
  Such texts are reported separately ("mixed") and are not counted as errors either way.
- Detection of current models varies by vendor and by sample; per-model samples are small (see the audit).
- The detector was trained and evaluated on English only.

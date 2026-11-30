# Rebuilding the AI-text detector

**Status on 2026-11-30.** The first build of this detector (October to November 2026) is lost. It lived only on a
temporary cloud machine, the repository had no remote, and the machine was deleted. What survives is in `archive/`:
- the final README and the comparison with other detectors;
- a cited fact sheet;
- every data source, with its URL;
- fragments of the code;
- the 13 result tables of the results dashboard.

This file is the plan for rebuilding the detector on a PC with more compute. It is written for the Claude Code
session that will do the work. That session also follows `CLAUDE.md`, which Claude Code loads automatically. Read
`CLAUDE.md` first: its rules come from the mistakes of the first build.

Throughout, **[FACTS §x]** points to a section of `archive/docs/FACTS.md`, which cites the surviving source of every
statement. **[new]** marks something the first build did not do or did not record: a suggestion to be decided and
documented, not a recovered fact.

---

## 0. Quick start (for the person, on the PC)

1. **Install the basics.** Install Git and Python 3.12. If the PC has an NVIDIA GPU, update its driver.
   - On Windows, either of two setups works:
     - native Windows with Git for Windows (Claude Code then uses Git Bash);
     - WSL 2 with Ubuntu, which is closest to the first build's Linux tools (`sh` scripts, llama.cpp). Keep the
       repository in the Linux home folder (`~/aidetect`), not under `/mnt/c`.
2. **Install Claude Code** (official guide: https://code.claude.com/docs/en/setup).
   - macOS, Linux or WSL: `curl -fsSL https://claude.ai/install.sh | bash`
   - Windows PowerShell: `irm https://claude.ai/install.ps1 | iex`
   - Check the install with `claude --version` and `claude doctor`.
3. **Check that the PC can push to GitHub**, for example with the GitHub CLI (`gh auth login`) or Git Credential
   Manager.
4. **Clone and start:** `git clone https://github.com/2lnly/aidetect.git`, then `cd aidetect`, then `claude`.
5. **Paste this as the first message:**

   > Read CLAUDE.md and REBUILD.md. We are rebuilding the AI-text detector they describe on this PC. Start with
   > milestone M0, then continue milestone by milestone, committing and pushing after each one. Ask me before you
   > spend money on API calls, and never ask me to paste an API key into the chat.

Keep the PC awake during long jobs. Every long job is resumable (`CLAUDE.md`), so a restart costs time, not work.

---

## 1. Goals (from the user's requests)

- A detector of AI-written text built on current research.
- **School essays first:** grade 6-12 essays, English learners, IB coursework and college essays.
- **Detection of the current top models matters most:** Claude, ChatGPT / OpenAI, Gemini, DeepSeek, Grok, GLM and
  Llama.
- False positives on real students, including non-native writers, as close to zero as possible.
- An honest comparison with other detectors, scored on the same items.
- An honest audit for overfitting.
- Tests on texts Claude writes itself and on public IB IAs (anonymised).

---

## 2. What survives and what is lost

| path | what it is | how far to trust it |
|---|---|---|
| `archive/docs/FACTS.md` | Fact sheet: architecture and every recorded setting, data and split rules, final results, comparisons, experiments, the 2026-11-07 overfitting audit, operational lessons, open problems. **The reference for this rebuild.** | Every fact cites the session summary [S] or a transcript record [T:n]. Independently checked. "Not recorded" marks the gaps. |
| `archive/docs/DATA_SOURCES.md` | Every dataset, benchmark and model, with URL, today's HEAD commit, licence and evidence code. | URLs checked twice on 2026-11-30. The versions the first build used are unknown, except 5 pinned commits (its §1). |
| `archive/docs/README_final.md` | The first build's final README. | Rebuilt by replaying every recorded edit on a full printout; an intermediate state matches its git blob id; independently rebuilt byte for byte. |
| `archive/docs/COMPARISON_final2.md` | The same-item comparison with other detectors. | Rebuilt from full printouts plus recorded diffs; independently rebuilt byte for byte. |
| `archive/recovered_code/` | 3 complete shell scripts, fragments of 29 files, names of 40 more (`INDEX.md`). | Only lines the transcript printed. **Most Python source is lost.** |
| `archive/results/*.csv` | 13 tables exported from the results dashboard (headline, by_test_set, human_fpr, essay_sets, comparison, baselines, kaggle_generators, experiments, redteam, own_texts, docs_ib, docs_textbook, docs_fullia). | Exported by the first build. IB documents anonymised. |

**Lost:**
- all Python code: the detector package, corpus builders, training, evaluation and the web UI;
- all data: downloads, processed corpora, frozen evaluation id lists, the Claude-written and red-team texts, the 185
  few-shot essays;
- the source lists of the IB and student-writing documents;
- feature stores, models, the trained bundle and the git history;
- the other docs (research survey, datasets catalogue, ESSAYS.md, RESULTS.md).

Rewriting the code is therefore most of the work. The specification is §5 below, together with **[FACTS §1]** and
the "How it works" section of `README_final.md`.

---

## 3. Working rules and conventions

`CLAUDE.md` holds the rules: push after every milestone; untrusted data; provenance; anonymisation; evaluation
discipline; operations. This rebuild also uses these conventions **[new]**:

- **`docs/decisions/NNN-<name>.md`:** one file per design decision or experiment.
  - Write the question, the data it may look at, and the adoption criteria **before** any result exists.
  - Commit it before the run.
  - Append the results and the verdict afterwards, without changing the criteria.
- **`docs/ENVIRONMENT.md`:** hardware, OS, driver, Python and package versions, model revisions, dtype and device.
- **`requirements.lock.txt`:** `pip freeze` of the working environment, committed.
- **`data/raw/_provenance.tsv`:** one row per source: directory, URL, commit or version, licence, download date,
  notes.
- **Secrets** (an OpenRouter key, for example) live in environment variables or in `.env`, which git ignores. Never
  in the chat, a commit or a log.

---

## 4. Milestone M0: hardware and software

### 4.1 Check and record the machine

Record CPU cores, RAM, GPU model and VRAM (`nvidia-smi`), free disk and OS in `docs/ENVIRONMENT.md`.

The first build ran on 4 CPU cores, 15-16 GB of RAM and no GPU. The project used about 20 GB (models 16 GB, results
2 GB, data 2.4 GB). Running out of disk (1.7 GB left) and RAM (OOM kills) were real problems **[FACTS §6.6, §7]**.

Plan for at least 60 GB free for the same design **[new]**. Bigger reader models need more: a 7-8B model is about
14-16 GB on disk in bf16.

### 4.2 Python environment

```bash
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
. .venv/bin/activate                # Windows PowerShell: .venv\Scripts\Activate.ps1
# PyTorch: pick the command for this machine (CUDA build for an NVIDIA GPU) at https://pytorch.org/get-started/locally/
pip install transformers scikit-learn lightgbm numpy scipy pandas huggingface_hub
pip install pypdf python-docx uvicorn fastapi   # [new] the CLI read .pdf/.docx; the web UI was an ASGI app
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pip freeze > requirements.lock.txt
```

The first build used Python 3.12, PyTorch 2.14 (CPU), transformers 5.x, scikit-learn and LightGBM **[FACTS §1.1]**.
Which PDF/DOCX and web libraries it used is not recorded.

### 4.3 Reader models

Hugging Face can be reached from a PC; the first build had to use Docker Hub copies because huggingface.co was
blocked. Download the two models:

```python
from huggingface_hub import snapshot_download
for repo, d in [("Qwen/Qwen3-0.6B", "models/qwen3-0.6b"), ("Qwen/Qwen3-1.7B", "models/qwen3-1.7b")]:
    print(repo, snapshot_download(repo, local_dir=d))
```

Record each model's revision in `_provenance.tsv`. On 2026-11-30 they were `c1899de289a0` (0.6B) and
`70d244cc86cc` (1.7B) **[DATA_SOURCES §7]**. The Docker tag the first build used is not recorded, so its weights
may have differed slightly.

**Use one device and dtype throughout [new].** Extract training features and score at inference with the same model
files, dtype and device, and store them in the bundle. Thresholds are quantiles of out-of-fold scores, so a feature
shift between training and inference moves the false-positive rate.

### 4.4 Optional tools

llama.cpp (`llama-server`) and GGUF builds of small models, only to regenerate the few-shot imitation set (§6.5).
Model names and sources are in **[DATA_SOURCES §7]**.

**M0 deliverable:** `docs/ENVIRONMENT.md` and `requirements.lock.txt`, committed and pushed.

---

## 5. Milestone M1: the detector package (specification)

Rewrite the package `detector/` and its tests. Each step lists the recorded settings. Every recorded number is in
**[FACTS §1]**.

### 5.1 Normalise

Apply NFKC. Normalise HTML line and paragraph breaks.

Inside words, normalise zero-width characters, odd spaces and Cyrillic/Greek look-alike letters within Latin words,
and **flag them as evasion attempts**.

Leave genuine Greek symbols, Cyrillic words, emoji joiners, BOMs and soft hyphens alone. **[FACTS §1.2]**

### 5.2 Prose filter

Do not score:
- tables, equation fragments and code;
- reference-list entries;
- verbatim repeats of an earlier paragraph.

Below 50 words of prose, abstain ("insufficient text", logit None). Below about 150 words, scores are unreliable.
**[FACTS §1.3]**

### 5.3 Chunks

Cut contiguous chunks of at most 256 tokens. Each chunk is an exact substring of the text and ends at a paragraph
boundary where possible, otherwise at a sentence boundary.

**Training chunks must be cut exactly as at inference.** **[FACTS §1.4]**

### 5.4 PairScorer

Run one forward pass each of the observer O (Qwen3-0.6B) and the performer P (Qwen3-1.7B). The two models must share
a vocabulary. For each token t, store:
- log p and rank;
- for every (sampling model A, scoring model B) pair, μ_AB = Σ_v A(v) log B(v) and s²_AB = Σ_v A(v) (log B(v))²;
- 32 sampled-token log-probs;
- mean-pooled hidden states from 4 layers per model.

Add one more pass of the observer, with the text framed as its own chat reply (the assistant context). **[FACTS §1.5]**

### 5.5 Features

Feature groups: `zs`, `sty`, `probe`, `mprobe`, `lex` and `aux` (the CNN group `seq` was tested and rejected). A
training log of a run other than the shipped one showed 238 features. **[FACTS §1.6]**

- **zs:** log-likelihood, log-rank, entropy, LRR, GLTR buckets, Binoculars (both orientations), Fast-DetectGPT
  analytic (all 4 orientations), per-token curvature quantiles, Lastde and Lastde++, DivEye surprisal moments,
  spectral/autocorrelation of surprisal.
- **aux:** the assistant-context gain, i.e. how much more likely the aligned observer finds the text as its own
  reply than as a plain document.
- **sty:** sentence-length burstiness, lexical diversity, punctuation, formatting, function-word profile,
  sloppiness markers, LLM-vocabulary lexicons.
- **Typography features** were also adopted; their group and definition are not recorded.
- **lex:** data-driven lexicon log-odds, cross-fitted.
- **probe / mprobe:** cross-fitted linear probes on the hidden states.
  - `probe` is fitted on every AI row.
  - The "modern probes" (`mprobe`) are fitted on humans vs current chat models only:
    `MODERN_SOURCES = ("claude_gen", "frontier", "redteam")`. In the ablation they raised held-out TPR at the 1%
    threshold from 29% to 46% (an earlier model) **[FACTS §1.7]**.

### 5.6 Meta-model

LightGBM over all features (colsample 0.5), with out-of-fold (OOF) meta scores from fold models.
- Folds are dataset families (§6.7).
- `essay_weight` stays at 1; up-weighting essays was tested and reverted.
- Training is deterministic within a process but not across processes. **[FACTS §1.8]**

### 5.7 Calibration and thresholds

Calibration: Platt scaling, `LogisticRegression(C=1e4, max_iter=1000)` on the OOF meta score, with sample weights.
It only sets the displayed P(AI); verdicts come from the thresholds. **[FACTS §1.9]**

Thresholds (§7) give five verdict tiers:
- "very likely AI-generated": above the 0.1%-FPR threshold;
- "likely AI-generated": above the 1% threshold;
- "possibly AI-generated / AI-assisted": above the 5% threshold;
- "inconclusive (within the range of human writing)": below that, while AI-likeness is at least 50%;
- "likely human-written": everything else.

Each result also gives a human percentile. **[FACTS §1.10-1.11]**

### 5.8 Documents

Score a document as the **token-weighted mean of its chunk logits**. This is conservative for long documents.

Also produce:
- per-sentence local P(AI) from a window model, for highlighting;
- optional TreeSHAP feature contributions (how the first build computed them is not recorded; LightGBM's
  `predict(..., pred_contrib=True)` gives them **[new]**).

Outputs: `prob_ai`, `logit`, `verdict`, `frac_chunks_flagged`, `human_percentile`, per-chunk results, `profile`,
`model`. **[FACTS §1.12-1.14]**

### 5.9 Interfaces

- CLI: `python -m detector.cli [--explain] [--json] [--profile school_essay] FILE...` (.txt, .md, .pdf, .docx, or
  `-` for stdin).
- Web UI on 127.0.0.1:8000.
- Python: `AIDetector("bundle").analyze(text, sentences=True, explain=False, profile=None)`.

An unknown profile raises ValueError (HTTP 400 in the server; argparse error, exit 2, in the CLI). **[FACTS §1.12,
§1.15]**

### 5.10 Tests

Test:
- formula checks (for example **[new]**: Binoculars and Fast-DetectGPT against a brute-force computation on a
  toy vocabulary);
- chunking, normalisation and prose invariants (for example **[new]**: chunks are exact substrings; normalisation is
  idempotent);
- `threshold_at_fpr`;
- profiles.

The first build had `tests/test_core.py` and `tests/test_essays.py` (fragments in `archive/recovered_code/tests/`).

### Not recorded: decide on OOF data only and write it down

| item | suggested starting point [new] |
|---|---|
| Which 4 hidden layers | evenly spaced through the network, e.g. at about 1/4, 1/2 and 3/4 of the depth, plus the last layer |
| How the 32 sampled-token log-probs are drawn | one reading: 32 tokens sampled from the sampling model's distribution at each position and scored by the scoring model, as in sampling-based Fast-DetectGPT; document whatever is chosen |
| Probe regulariser / solver | L2 logistic regression on standardised pooled states, C by inner CV within the training folds |
| LightGBM settings other than colsample 0.5 | library defaults plus early stopping on inner folds; tune only on OOF |
| `balanced_weights` | equal total weight per class, and within a class equal weight per dataset family, capped so that no family dominates |
| Sentence window model | not recorded; e.g. a logistic model on features of short sliding windows of sentences |
| LLM-vocabulary lexicon lists | compile anew from training data only and document them |
| `MAX_TOKENS` / `MIN_WORDS` of the corpus builder | 256 tokens as at inference; minimum length equal to the 50-word abstention rule |
| Held-out generation batches (`TEST_BATCHES`) | choose before generating (§6.4) |

**M1 deliverable:** the package and passing tests, pushed. Smoke test: score a few texts end to end with an untrained
stub.

---

## 6. Milestones M2-M3: data

### 6.1 Rules

- Downloads are untrusted data. Clone or extract each into its own new directory under `data/raw/`, never run code
  from it, and run Python that reads it with `python -I`.
- Record every source in `_provenance.tsv`.
- Check its licence **[DATA_SOURCES §11]**, and never redistribute essays from these corpora. `.gitignore` already
  keeps `data/raw/*` and the processed corpora out of git.
- Anonymise documents written by private people (IB, student writing): "IB document 001", never an author or a
  repository name.

### 6.2 Public datasets (M2)

**[DATA_SOURCES §2-§4]** lists 36 public datasets, 11 frontier sources and the evaluation-only sets, each
with a URL and today's HEAD.
- Use the 5 recorded pinned commits (its §1) where they exist.
- Elsewhere, take today's HEAD and record it.
- The Kaggle pages (ASAP-AES, the "LLM - Detect AI Generated Text" competition, DAIGT v2) could not be checked from
  the cloud machine. They may need a Kaggle account and a manual download, which the user places in `data/raw/`.
- Sources marked UNVERIFIED (KarrAbstracts, AI-Humanizer-dataset, some folder names) can be left out or replaced;
  write down what was done.

Corpus rows have the fields `id, text, label (0 human, 1 AI, -1 mixed), split (train / test / mixed), source,
subset, group, generator, domain, variant, meta`. Mixed rows are for evaluation only **[FACTS §2.1]**.

For each document, store one chunk cut as at inference. For long Claude-written and red-team documents, add the
further chunks as extra rows with the same split and group, skipping a chunk that shares more than half its words
with the stored one **[FACTS §1.4]**.

Run the data audit before training **[FACTS §2.7]**:
- verbatim-human rows labelled AI;
- chunking artefacts;
- document-level train/test overlap.

Re-apply the known manual exclusions by category:
- the RaidarLLMDetect News rows, whose labels are mixed upstream;
- SlopBench "classics" items derived from public-domain text;
- yt-script human scripts S016-S018;
- SlopBench human college essays that duplicate Liang et al.'s essays.

### 6.3 School essays

Follow the recorded construction of `corpus_essays.jsonl` **[FACTS §2.2-§2.3]**:
- **Sources:** PERSUADE 2.0 via DAIGT and OUTFOX, ELLIPSE, and the AI essays of DAIGT, OUTFOX and GEDE.
- **Placeholders:** filled consistently.
- **Splits:**
  - DAIGT rows split by a text hash;
  - grouped units are OUTFOX essay ids and GEDE question ids;
  - no GEDE test row from a question that has training rows;
  - no new row that shares text with an earlier corpus.
- **Filtering:** filter only against the corpora listed **before** it, so that a rebuild is byte-identical.

### 6.4 Text generated for the project (M3)

The first build's Claude-written texts are lost and cannot be downloaded. They were written by Claude Opus,
Sonnet and Haiku 5.5 and Fable 5.1, in rounds r1-r14 **[FACTS §2.2; DATA_SOURCES §8]**:
- **Genres:** IB coursework, university, web, general, and school essays (grades 6-12, English learners,
  IB/high-school, college course papers, essays for the ASAP prompts).
- **Styles:** default, student voice, "humanized", casual, "notes to prose".
- **Extras:** paraphrase attacks, and human texts polished by Claude (the mixed class).

To regenerate them **[new]**:
- **Writers:** have subagents of different models write the documents. Claude Code's Agent tool takes a `model`
  alias: `opus`, `sonnet`, `haiku`, `fable`.
- **Prompts:** vary them the way real users ask (a student's assignment brief, a rubric, a word limit). Record
  every prompt.
- **Storage:** one JSON file per document under `data/raw/claude_gen/<batch>/` (text, model, prompt, genre, style,
  batch, date). **Commit them:** generated text cannot be regenerated identically, so `.gitignore` keeps this
  folder.
- **Held-out batches:** **before** generating, decide which whole batches are held out and write it to
  `data/raw/claude_gen/SPLITS.json`.
- **Evaluation-only sets:**
  - complete IB documents (the first build had 39, `fullia`);
  - human texts polished by Claude (the mixed class);
  - Claude essays on the ASAP prompts (48).
- **Balance:** the first build's AI training rows were 45% Claude, and 37% were written by the project itself
  **[FACTS §2.2, §6.4]**. Cap any single family's share (for example at 25%) and fill the rest with other vendors'
  text (§10.1).

**Red-team texts:** evasion texts written by Claude agents under 10 strategies. Persona, noise, style mimicry and
self-paraphrase are recorded; the other six are not. Hold out whole strategies, and never train on a red-team text
that imitates a test-split human document **[FACTS §2.2-§2.3]**.

**Few-shot student imitations (evaluation set):** four small local models (Llama 3.2 3B Instruct, Granite 4.1 3B,
SmolLM3 3B, Qwen3.5 4B, 4-bit GGUF) served by llama.cpp `llama-server`. The recipe is recorded in full **[FACTS §5]**:
- raw `/completion` (no chat template), with three training PERSUADE essays and then "Essay 4:";
- temperature 1.0-1.6, min_p 0.05;
- copy, length and heading filters; 185 of 200 accepted.

Training on these essays was tested and rejected, so they are an evaluation set. Put other vendors' generations
under `data/raw/generated/<model>/`, which is also committed.

### 6.5 Human hard negatives and IB documents

- **Pre-ChatGPT student writing** (school reports, NEA write-ups, lab reports, ESL writing), from git-dated GitHub
  repositories. It is the human class's hardest negatives and stays **one CV family**: splitting it by author
  raised held-out FPR at the 1% threshold from 0.1% to 4.0% (an earlier model) **[FACTS §1.10, §2.2]**.
- **Public IB IAs, EEs and TOK essays**, for evaluation only. The first build had 118 pre-ChatGPT and 32 post-2022
  documents, the latter of unknown authorship and reported, not used as ground truth.
- Both source lists are lost. Search again with the recorded method **[DATA_SOURCES §9]**: GitHub repository search
  restricted with `pushed:<2022-11-30`, with queries like `"extended essay"`, `IB language:TeX IA` and
  `"lab report" language:TeX`. Keep git-date evidence for each document, and anonymise.
- **OpenStax textbook sections from before 2022-11** (79 in the first build): edited human prose, evaluation only.

### 6.6 Evaluation-only document sets

Rebuild each with its recorded rule **[FACTS §2.6]**:
- asap
- persuade
- ellipse
- kaggle
- slop
- bias (Liang et al. 2023)
- humdet (Russell et al. 2025)
- bench2026
- gedecmp
- ib
- textbook
- fullia
- fewshot
- splice

Freeze each set's ids in `data/processed/eval_<set>_ids.json` the first time it is built, and commit the list
(with anonymised ids for IB and student documents).

Overlap rules:
- **persuade / ellipse:** an essay is rejected if it shares 3 or more 8-word shingles with a row of the indexed essay
  datasets.
- **kaggle:** an essay is excluded if any corpus row has at least 50% of its shingles in it.

Shingles are lower-cased `\w+` tokens in 8-word windows, hashed with crc32 **[FACTS §2.6]**.

### 6.7 Splits, CV families and held-out rows

**[FACTS §2.3-§2.5]**
- **CV folds** are whole datasets or dataset families. All school essays form one family (`school_essays`), and
  student writing is one family.
- **Held-out rows:** a test row is held out when no training row shares its family. Other test rows are
  in-distribution, and **held-out numbers are the headline**.
- **Generated text:** whole batches or sources are held out, except HumanizerBench, which is split by tool.
- **Never held out:** a batch generated from training-split seeds.

**M2/M3 deliverables:** download and build scripts, `_provenance.tsv`, frozen id lists, the generated texts, and a
data report (counts by split, family and generator; overlap scan), pushed.

---

## 7. Milestone M4: features, training, calibration, thresholds

- **Extraction:** extract features for every corpus row with resumable `.part` streams, and run a coverage check
  after merging.
  - The first build's shipped training log left out 2,198 AI training rows and 1,096 human and 1,047 AI test rows
    "without features", for reasons that are not recorded **[FACTS §2.1, §7]**.
  - This time, abort on any missing row, or log every exclusion with its reason.
- **Training:** fit with family CV and OOF meta scores (§5.6), then calibrate (§5.7).
- **Thresholds:** compute them from OOF scores of training humans, the same rule as the first build **[FACTS §1.10]**:

```python
import math
import numpy as np

def threshold_at_fpr(h, f):
    """At most a share f of the human scores h lie strictly above the returned threshold."""
    s = np.sort(np.asarray(h, dtype=float))
    k = math.ceil((1 - f) * len(s)) - 1
    return float(s[k])          # a text is flagged when its score is > this threshold (strict)
```

- **Choosing each tier's threshold:** for each target FPR (0.001, 0.01, 0.05), take the **highest** threshold over
  "all training humans" and each reference set with at least 100 texts, and record which set set it. The reference
  sets are "student writing" (pre-ChatGPT coursework) and "school essays".
  - The first build's defaults were 6.68 / 5.46 / 4.15, all set by student writing.
  - Its pooled thresholds were 6.38 / 3.60 / 1.05.
  - Pooled thresholds would have flagged 7.0% of OOF student writing at the 1% tier, against 0.96% for the
    student-safe ones **[FACTS §1.10]**.
- **`school_essay` profile** (opt-in, grade 6-12 and English-learner essays): drop the student-writing reference.
  It is not meant for college, university or IB coursework **[FACTS §1.12]**.
- **Bundle:** write it with a schema version and a fingerprint, plus a report JSON with the OOF, in-distribution and
  held-out results.

**Train models A and B:** A without the 2025-26 frontier data, to measure transfer to unseen vendors; B with it, for
shipping **[FACTS §5]**. Repeat each training as a separate process (at least 2 runs). Five retrains of the first
build's configuration spanned 66.2-72.2% 'likely' on held-out data **[FACTS §3.1]**.

**M4 deliverable:** extraction and training scripts plus the reports (JSON/CSV), pushed. The bundle and features
stay out of git; the scripts regenerate them.

---

## 8. Milestone M5: evaluation protocol

1. **Three views, always kept apart:** OOF (training data, family CV), in-distribution test, and **held-out test**
   (the headline).
2. **Report-only sets.** No design decision looks at them; score them once per milestone, after the decisions.
   - For the rebuild: kaggle, persuade, ellipse, asap (both sides), fewshot, fullia, ib, textbook, and every set built
     for §10.1.
   - In the first build, at least 30 trained variants were scored on held-out rows before the configuration was
     fixed, and many decisions looked at held-out results **[FACTS §6.5]**. This time, decisions use OOF data only.
3. **Contamination check** before reporting any set: compare 8-word shingles of every evaluation document with every
   training row, report the overlap, and recompute without overlapping documents **[FACTS §6.2]**.
4. **Matched-FPR numbers** use `threshold_at_fpr` only, never an interpolated quantile.
5. **Score caches** live in `results/docs_eval/<set>__<bundle tag>.json` and carry the bundle fingerprint; refuse a
   cache from another bundle.
6. **Comparisons with other detectors** use the same items, scored whole through the production API.
   - **Published outputs of other detectors:** see **[DATA_SOURCES §5]**.
   - **Local baselines:**
     - Desklib AI Text Detector v1.01 (`desklib/ai-text-detector-v1.01`): first 768 tokens, sigmoid, threshold 0.5.
     - OpenAI's RoBERTa GPT-2 output detector (`openai-community/roberta-base-openai-detector`): first 510 tokens,
       softmax index 0, threshold 0.5.
   - Load both without running downloaded code. Their caches carry a sha of the scored text and a `complete` flag;
     label partial runs **[FACTS §4]**.
7. **Small samples:** with 27-46 documents per model, a rate is uncertain by about ±10-15 points. Report the counts
   and Wilson intervals **[new]**.
8. **Audit (M6):** repeat the 2026-11-07 audit on the rebuild **[FACTS §6]**: contamination, per-model detection,
   generalisation, test-set reuse, models and tools. Have an independent verifier recompute each claim.

---

## 9. What the first build achieved (targets)

These are from the shipped model, fingerprint `c32bc1473da2a6ec` **[FACTS §3-§4]**. Sets built from public data
(marked P) can be compared directly with the rebuild. Sets that depend on regenerated or re-collected texts (marked
R) cannot be compared exactly.

| set | result of the first build |
|---|---|
| held-out chunks (1,486 human / 3,403 AI), R | AUROC 0.9949; very likely 37.5% at 0% FPR; likely 69.6% at 0.07% (1 human); possibly 84.9% at 0.34% |
| human essays: ASAP 987, PERSUADE 1,000, ELLIPSE 600, Kaggle 1,500 (P) | 0 flagged, at the default and the school-essay thresholds |
| Liang et al. human texts (394, P) | 0 at likely and possibly (school-essay profile: 'possibly' on 4 of 91 TOEFL, 2 of 70 college and 1 of 145 CS224N texts) |
| Russell et al. articles (150 human / 150 AI, P) | humans 0 flagged; AI 73.3% likely / 94.0% possibly; AUROC 1.000 |
| 2026 AI Detector Benchmark (992 of 1,000 scored, P) | 89.4% likely at 0/492 human FPR; 95.6% possibly at 1/492; AUROC 0.9996 |
| SlopBench essays (249 human / 249 AI, P) | AUROC 1.000; 97.2% likely; no human flagged at default |
| Kaggle competition test essays (1,500 human / 2,209 AI, P) | AUROC 0.919; 8.9% likely / 24.4% possibly (the clearest weakness) |
| few-shot imitations (185) vs PERSUADE humans, R | AUROC 0.998; 5.9% likely / 13.5% possibly |
| pre-ChatGPT IB documents (118) and OpenStax sections (79), R | none flagged |
| complete AI-written IB documents (39), R | 11 likely, 33 possibly or more |
| held-out red-team texts (54), R | 24 likely or more, 44 possibly or more |

Where the first build fell short **[FACTS §4.11, §6.3]**:
- At its operating point, some commercial detectors catch more AI text at the same or a slightly higher FPR:
  GPTHumanizer 96.0% at 0%, GPTZero 99.6% at 2.2%, Pangram 98.0% at 2.0%.
- Base-model student imitations (the Kaggle PaLM 2 / Gemini essays) mostly score like human essays.
- Gemini is the weakest family.
- Most current flagship models were never tested.

### Proposed parity criteria for M5 [new]

Copy these to `docs/decisions/001-parity.md` and adjust them before the first evaluation run, never after. The rebuild
reaches parity when **both** separately trained runs meet all four:
1. Held-out chunk AUROC ≥ 0.99.
2. On every public human set in the table (ASAP, PERSUADE, ELLIPSE and Kaggle humans, Liang, Russell and
   bench2026 humans), no document is flagged 'likely' and at most 0.5% are flagged 'possibly'. The same holds on the
   re-collected pre-ChatGPT IB documents and textbook sections.
3. AUROC no more than 0.01 below the first build on Kaggle (0.919), Russell (1.000), bench2026 (0.9996) and SlopBench
   (1.000).
4. 'Likely' detection on the bench2026 and Russell AI texts no more than 10 points below the first build (89.4%,
   73.3%).

---

## 10. Improvements after parity (M7 onward), in priority order

Each item gets a `docs/decisions/` file with criteria written first.

1. **A test set of the current top models.**
   - The 2026-11-07 audit found that one OpenRouter key covers all ten vendors it considered.
   - The 2026-11-07 estimate: about $80 at listed prices (about $85 with the fee) for 300 documents from each of
     about 31 current models, before reasoning tokens **[FACTS §6.6]**. Re-check the catalogue and prices, and get
     the user's approval before spending.
   - The user creates the key and sets it as an environment variable (e.g. `OPENROUTER_API_KEY`) on the PC; it is
     never pasted into the chat.
   - Use a fixed prompt bank centred on school essays and coursework, with web and fiction for contrast. Hold out
     whole models, and keep a report-only subset.
   - Store everything under `data/raw/generated/` with request parameters, and commit it.
   - The flagships with no test text in the first build are listed in **[FACTS §6.3]**.
2. **Gemini coverage.** The first build had no whole-document test of any 2024-26 Gemini, and Gemini was weakest on
   chunks (68.8% likely; 2.0 Flash 34.8%) and in OOF fiction (17/42) **[FACTS §8]**. Add training and test text from
   current Gemini models.
3. **Rebalance training away from Claude** (45% of AI training rows) with text from other vendors (item 1),
   holding out whole models.
4. **Bigger or better reader models on the GPU.**
   - Try a larger observer/performer pair that shares a tokenizer, as an experiment against parity.
   - Base models are reachable now (check, e.g., the Qwen3 `-Base` checkpoints). An alignment-imprint feature
     (aligned vs base log-likelihood) could replace the assistant-context gain, which the first build used as a
     proxy because no base model was reachable **[FACTS §1.6]**.
5. **A fine-tuned encoder classifier as one more stack member** (DeBERTa-v3-style).
   - This was not a recommendation of the first build.
   - For: Desklib separates the Kaggle essays better (AUROC 0.974 vs 0.919) and caught all few-shot imitations.
   - Against: it flagged 8.5% of Kaggle humans, 53.8% of TOEFL essays and 66% of Russell's human articles
     **[FACTS §8]**.
   - Adopt it only if the human false-positive criteria still hold.
6. **Student-imitation essays.** Training on few-shot essays did not help; the recorded follow-up was "more or
   different few-shot data" **[FACTS §5, §8]**.
7. **More human false-positive sets for school essays.** PELIC (learner writing, CC BY-NC-ND 4.0) and W&I+LOCNESS
   were blocked for the first build but answer now **[DATA_SOURCES §10]**. Check their licences.
8. **RAID**, through the HF dataset `liamdugan/raid`. Submitting to its public leaderboard is a public pull request:
   the user's decision.
9. **New stories from current flagships** (lechmazur `stories_wc/`, EQ-Bench). Caution: lechmazur and EQ-Bench were
   **training families** in the first build, so their new stories are in-distribution unless those families are kept
   out of training.
10. **The essay-profile trade-off:** sensitivity against false positives on unseen writer populations
    **[FACTS §6.4]**.

---

## 11. Milestone plan

Push after every milestone.

| milestone | work | deliverable |
|---|---|---|
| M0 | hardware check, environment, reader models (§4) | `docs/ENVIRONMENT.md`, `requirements.lock.txt` |
| M1 | `detector/` package and tests (§5) | code and passing tests |
| M2 | public data, corpus build, audit, frozen evaluation ids (§6.1-6.3, 6.5-6.7) | scripts, `_provenance.tsv`, id lists, data report |
| M3 | generated text: Claude documents, red-team, few-shot set (§6.4) | `data/raw/claude_gen/`, `data/raw/generated/`, `SPLITS.json` |
| M4 | features, models A and B, calibration, thresholds, profiles (§7) | reports; bundle regenerable by script |
| M5 | evaluation on every set, comparison with other detectors, parity verdict (§8-9) | `docs/RESULTS.md`, `docs/COMPARISON.md`, CSV/JSON |
| M6 | audit with independent verification (§8.8) | `docs/AUDIT.md` |
| M7+ | improvements (§10), one decision file each | decision files, updated reports |

---

## 12. Pitfalls the first build hit

**[FACTS §7]**
- **OOM kills** ended model servers silently. Limit concurrent model processes, check `dmesg` or the system log, and
  make every job resumable.
- **pgrep/pkill self-match.** A pattern in the same command line matched its own wrapper. Kill by PID.
- **Interpolated quantiles** overstated matched-FPR results. Use `threshold_at_fpr`.
- **Adoption on overstated evidence.** Essay weighting was adopted on its own test splits, then reverted. Write the
  criteria first and judge generalisation.
- **Wrong model's numbers.** Previous-model numbers were once reported as current. Fingerprint every cache.
- **Unreproducible corpus build.** A builder read corpora added later. Filter only against earlier corpora and check
  that a rebuild is byte-identical.
- **Stale features.** Extraction skips ids it has already seen, so features of changed text could be reused. Save
  the rows the features were made for and compare before running.
- **Claims without checks.** "Shares no text with any corpus row" was false; two README checks found 26 problems.
  Verify every number against the data files.
- **Wrong commands in docs.** Brace lists such as `--set {a,b}` broke argparse. Use one set or detector per run.
- **Total loss.** Push after every milestone. Keep generated text in git.

---

## 13. Where to find things

| topic | where |
|---|---|
| every recorded setting | `archive/docs/FACTS.md` §1 |
| data composition, splits, CV families, evaluation sets, exclusions | FACTS §2 |
| final results, previous model | FACTS §3 |
| same-item comparisons (Liang, ASAP, PERSUADE/ELLIPSE, Kaggle, few-shot, SlopBench, ELLIPSE nine detectors, GEDE, Russell, 2026 benchmark) | FACTS §4; `archive/docs/COMPARISON_final2.md` |
| experiments adopted and rejected, with numbers | FACTS §5 |
| overfitting / contamination audit, per-model tables | FACTS §6 |
| operational lessons | FACTS §7 |
| open problems | FACTS §8 |
| URLs, commits, licences of all data and models | `archive/docs/DATA_SOURCES.md` |
| surviving code | `archive/recovered_code/INDEX.md` |
| the first build's README and reproduce commands | `archive/docs/README_final.md` |
| the dashboard's result tables | `archive/results/*.csv` |

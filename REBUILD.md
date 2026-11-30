# Rebuilding the AI-text detector

**Status on 2026-11-30.** The first build of this detector (October to November 2026) is lost. It lived only on a
temporary cloud machine, the repository had no remote, and the machine was deleted. What survives is in `archive/`:
- the final README and the comparison with other detectors;
- a cited fact sheet;
- every known data source, with its URL where one could be found;
- fragments of the code;
- the 13 result tables of the results dashboard.

This file is the plan for rebuilding the detector on a PC with more compute. It is written for the Claude Code
session that will do the work. That session also follows `CLAUDE.md`, which Claude Code loads automatically. Read
`CLAUDE.md` first: its rules come from the mistakes of the first build.

Throughout, **[FACTS §x]** points to a section of `archive/docs/FACTS.md`, which cites the surviving source of every
statement. **[new]** marks something the first build did not do or did not record: a suggestion to be decided and
documented, not a recovered fact.

**This GitHub repository is public.** Never commit corpus text, documents by private people or secrets (§3, §6.1).

---

## 0. Quick start (for the person, on the PC)

1. **Install the basics.** Install Git and Python 3.12. If the PC has an NVIDIA GPU, update its driver.
   - On Windows, either of two setups works:
     - native Windows with Git for Windows (Claude Code can then use Git Bash);
     - WSL 2 with Ubuntu, which is closest to the first build's Linux tools (`sh` scripts, llama.cpp). Keep the
       repository in the Linux home folder (`~/aidetect`), not under `/mnt/c`.
   - Under WSL, update the NVIDIA driver in Windows only, and do not install a Linux NVIDIA driver inside WSL.
   - On Ubuntu or WSL: `sudo apt install python3.12 python3.12-venv` (Ubuntu 24.04). On other releases, install
     3.12 another way, for example with `uv python install 3.12`.
2. **Install Claude Code** (official guide: https://code.claude.com/docs/en/setup).
   - macOS, Linux or WSL: `curl -fsSL https://claude.ai/install.sh | bash`
   - Windows PowerShell: `irm https://claude.ai/install.ps1 | iex`
   - Check the install with `claude --version` and `claude doctor`.
3. **Check that the PC can push to GitHub**, for example with the GitHub CLI (`gh auth login`) or Git Credential
   Manager.
4. **Clone and start:** `git clone https://github.com/2lnly/aidetect.git`, then `cd aidetect`, then `claude`.
5. **Paste this as the first message:**

   > Read CLAUDE.md and REBUILD.md. We are rebuilding the AI-text detector they describe on this PC. Start with
   > milestone M0, then continue milestone by milestone. Commit and push after every new script, data build, model
   > report or evaluation result, and at the end of each milestone. Ask me before you spend money on API calls,
   > and never ask me to paste an API key or token into the chat.

Keep the PC awake during long jobs. Every long job is resumable (`CLAUDE.md`), so a restart costs time, not work.

---

## 1. Goals

From the user's requests:
- **A detector built on current research** (the original request).
- **School essays.** The user asked to "focus more on essays for school". The first build read this as grade 6-12
  essays and English learners, and its Claude essay rounds also covered IB, high-school and college prompts. The
  original request also named public IB IAs.
- **Detection of the current top models matters most** (the user's latest priority, 2026-11-07): Claude,
  ChatGPT / OpenAI, Gemini, DeepSeek, Grok, GLM and Llama.
- **An honest comparison** with other detectors on the same items, and **an honest audit** for overfitting.
- **Tests on texts Claude writes itself** and on public IB IAs (anonymised).

The first build's own design goal, not a user request: false positives on real students, including non-native
writers, as close to zero as possible.

---

## 2. What survives and what is lost

| path | what it is | how far to trust it |
|---|---|---|
| `archive/docs/FACTS.md` | Fact sheet: architecture and every recorded setting, data and split rules, final results, comparisons, experiments, the 2026-11-07 overfitting audit, operational lessons, open problems. **The reference for this rebuild.** | Every fact cites the session summary [S] or a transcript record [T:n]. Independently checked. "Not recorded" marks the gaps. |
| `archive/docs/DATA_SOURCES.md` | Every known dataset, benchmark and model, with URL, today's HEAD commit and licence where found, plus an evidence code. UNVERIFIED marks the gaps (its §12). | URLs checked twice on 2026-11-30. The versions the first build used are unknown, except 5 pinned commits (its §1). |
| `archive/docs/README_final.md` | The first build's final README. | Rebuilt by replaying every recorded edit on a full printout; an intermediate state matches its git blob id; independently rebuilt byte for byte. |
| `archive/docs/COMPARISON_final2.md` | The same-item comparison with other detectors. | Rebuilt from full printouts plus recorded diffs; independently rebuilt byte for byte. |
| `archive/recovered_code/` | 3 complete shell scripts, fragments of 29 files, names of 40 more (`INDEX.md`). | Only lines the transcript printed. |
| `archive/results/*.csv` | 13 tables exported from the results dashboard (headline, by_test_set, human_fpr, essay_sets, comparison, baselines, kaggle_generators, experiments, redteam, own_texts, docs_ib, docs_textbook, docs_fullia). | Exported by the first build. IB documents anonymised. |

**Lost:**
- most Python code: the detector package, corpus builders, training, evaluation and the web UI. Only fragments
  survive, some nearly complete; see `archive/recovered_code/INDEX.md`.
- all data: downloads, processed corpora, frozen evaluation id lists, the Claude-written and red-team texts, the 185
  few-shot essays;
- the source lists of the IB and student-writing documents;
- feature stores, models, the trained bundle and the git history;
- the other docs (research survey, datasets catalogue, ESSAYS.md, RESULTS.md).

Rewriting the code is therefore most of the work. The specification is §5 below, together with **[FACTS §1]** and
the "How it works" section of `README_final.md`.

---

## 3. Working rules and conventions

`CLAUDE.md` holds the rules: push often; untrusted data; provenance; anonymisation; evaluation discipline;
operations.

A *milestone* in `CLAUDE.md` means each new script, finished data build, model report or evaluation result. The
M0-M7 stages of this guide (§11) are larger, so push many times within each of them.

This rebuild also uses these conventions **[new]**:

- **`docs/decisions/NNN-<name>.md`:** one file per design decision or experiment, numbered in the order they are
  written. `001-parity.md` is reserved for the parity criteria (§9), so start the others at 002.
  - Write the question, the data it may look at, and the adoption criteria **before** any result exists.
  - Commit it before the run.
  - Append the results and the verdict afterwards, without changing the criteria.
- **`docs/ENVIRONMENT.md`:** hardware, OS, driver, Python and package versions, model revisions, dtype and device.
- **`requirements.lock.txt`:** `pip freeze --exclude-editable` of the working environment, committed. A CUDA build of
  PyTorch freezes as `torch==X+cuNNN`, which PyPI does not have, so add the PyTorch index URL as an
  `--extra-index-url` line at the top of the file (again after every re-freeze) and in `docs/ENVIRONMENT.md`.
- **`data/raw/_provenance.tsv`:** one row per source: directory, URL, commit or version, licence, download date,
  notes.
  - **Exception for documents by private people** (IB, student writing): the committed file gets one row per
    anonymised set, with directory, search queries, search date, document count and licence status, but no URL or
    repository name.
  - The map from "IB document 001" to repository URL, commit and git-date evidence goes in
    `data/raw/_private_sources.tsv`. `data/raw/*` keeps that file out of git; back it up outside the repository.
- **Secrets** (an OpenRouter key, for example):
  - They live in environment variables or in `.env`, which git ignores. The person sets the variable before
    starting `claude`, because a running session does not see one set later.
  - At M0, add `{"permissions": {"deny": ["Read(./.env)", "Read(./.env.*)"]}}` to `.claude/settings.json`, and
    never print a key (`echo`, `env`, `printenv`).
  - Never put a key in the chat, a commit or a log.
- **Before each commit**, check `git status` and make sure no corpus text, private document or secret is staged.

---

## 4. Milestone M0: hardware and software

### 4.1 Check and record the machine

Record CPU cores, RAM, GPU model and VRAM (`nvidia-smi`), free disk and OS in `docs/ENVIRONMENT.md`.

The first build ran on 4 CPU cores, 15-16 GB of RAM and no GPU. The project used about 20 GB (models 16 GB, results
2 GB, data 2.4 GB). Running out of disk (1.7 GB left) and RAM was a real problem: OOM kills ended runs, and the
first build allowed at most 3 model-loading processes at once **[FACTS §6.6, §7]**.

Plan for at least 60 GB free for the same design **[new]**. Bigger reader models need more: a 7-8B model is about
14-16 GB on disk in bf16.

### 4.2 Python environment

```bash
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
# PyTorch: pick the command for this machine (CUDA build for an NVIDIA GPU) at https://pytorch.org/get-started/locally/
.venv/bin/python -m pip install transformers scikit-learn lightgbm numpy scipy pandas huggingface_hub
.venv/bin/python -m pip install pypdf python-docx uvicorn fastapi       # [new] .pdf/.docx input; the web UI
.venv/bin/python -m pip install backports.zstd pyarrow openpyxl  # lechmazur .zst, parquet scores (both in the first
                                                                  # build's env); openpyxl for ASAP .xlsx [new]
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.venv/bin/python -m pip freeze --exclude-editable > requirements.lock.txt   # then re-add the --extra-index-url line
```

**Call the interpreter by path in every command.** Each command Claude Code runs is a new process, so activating
the venv does not last. On native Windows the path is `.venv/Scripts/python.exe` (Git Bash) or
`.venv\Scripts\python.exe` (PowerShell). Alternatively, quit Claude Code, activate the venv in the terminal and start
`claude` again.

**Make the package importable under `python -I` [new].** `CLAUDE.md` asks for `python -I` when reading downloaded
data. `-I` puts neither the script's folder nor the current folder on `sys.path` and ignores `PYTHONPATH`, so
`import detector` would fail.
- Create `detector/__init__.py` (an empty stub at M0).
- Write a `pyproject.toml` that names the package explicitly. Setuptools' automatic discovery refuses this layout,
  because the root also holds `archive/` and later `data/`, `models/`, `results/` and `bundle/`. It needs
  `[build-system]` (`requires = ["setuptools>=61"]`, `build-backend = "setuptools.build_meta"`), `[project]` with
  `name` and `version`, and `[tool.setuptools.packages.find]` with `include = ["detector*"]`.
- Run `.venv/bin/python -m pip install -e .`. It writes `<name>.egg-info/` into the repository root, which
  `.gitignore` already ignores (`*.egg-info/`).
- Under `-I` a script still cannot import a sibling script, so put every helper that more than one script uses
  (shingles, the text hash, loaders, the corpus list) in the package.

The first build instead inserted both the repository root and `scripts/` into `sys.path` at the top of each script,
because its scripts imported each other (for example `from final_train import CORPORA`).

The first build used Python 3.12, PyTorch 2.14 (CPU), transformers 5.x, scikit-learn and LightGBM **[FACTS §1.1]**.
Which PDF/DOCX libraries and which web framework it used is not recorded. The server was an ASGI app that could run
under uvicorn (`AIDETECTOR_BUNDLE=bundle uvicorn detector.server:app`) **[FACTS §1.15]**.

### 4.3 Reader models

Hugging Face can be reached from a PC; the first build had to use Docker Hub copies because huggingface.co was
blocked. Download the two models at the revisions that were current on 2026-11-30 **[DATA_SOURCES §7]**:

```python
from huggingface_hub import snapshot_download
for repo, rev, d in [("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "models/qwen3-0.6b"),
                     ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "models/qwen3-1.7b")]:
    print(repo, rev, snapshot_download(repo, revision=rev, local_dir=d))
```

Record both revisions in `_provenance.tsv`. The Docker tag the first build used is not recorded, so its weights may
have differed slightly.

**Use one device and dtype throughout [new].** Extract training features and score at inference with the same model
files, dtype and device, and store them in the bundle. Thresholds are quantiles of out-of-fold scores, so a feature
shift between training and inference moves the false-positive rate.

### 4.4 Optional tools

llama.cpp (`llama-server`) and GGUF builds of small models, only to regenerate the few-shot imitation set (§6.4).
Model names and sources are in **[DATA_SOURCES §7]**.

The first build took Llama 3.2 3B Instruct from Docker Hub (`ai/llama3.2:3B-Q4_K_M`). On Hugging Face, Llama 3.2 is
gated: the person accepts its licence and logs in in their own terminal (`hf auth login`). The same goes for any
Kaggle token. Never paste a token into the chat.

**M0 deliverables:** `docs/ENVIRONMENT.md`, `requirements.lock.txt`, the model rows of `_provenance.tsv`,
`.claude/settings.json` with the deny rule (§3), and `pyproject.toml`. Commit and push them.

---

## 5. Milestone M1: the detector package (specification)

Rewrite the package `detector/` and its tests. Each step lists the recorded settings. Every recorded number is in
**[FACTS §1]**.

**Reuse the code that survives verbatim** in `archive/recovered_code/detector/model.py.fragments.md`:
- `threshold_at_fpr`
- `pick_thresholds`
- `Calibrated` (Platt scaling; correct its docstring, because calibration also sets the 50% line between
  "inconclusive" and "likely human-written", §5.7)
- `SCHEMA_VERSION`
- `MODERN_SOURCES`
- `thresholds_for`

Other recoverable pieces are listed in `INDEX.md`: almost all of `exp_essay_weight.py` (137 of 140 lines), most of
`eval_docs.py` (187 of 302), about half of `bench_compare.py` (444 of 909), and 104 lines of `train.py` (a file of at
least 372 lines).

### 5.1 Normalise

Apply NFKC and normalise HTML line and paragraph breaks.

Normalise zero-width characters inside words, odd spaces, and Cyrillic/Greek look-alike letters within Latin words,
and **flag them as evasion attempts**. Leave genuine Greek symbols, Cyrillic words, emoji joiners, BOMs and soft
hyphens alone. **[FACTS §1.2]**

### 5.2 Prose filter

Do not score tables, equation fragments, code, reference-list entries, or verbatim repeats of an earlier paragraph.

Below 50 words of prose, abstain ("insufficient text", logit None). Below about 150 words, scores are unreliable.
**[FACTS §1.3]**

### 5.3 Chunks

Cut contiguous chunks of at most 256 tokens. Each chunk is an exact substring of the text and ends at a paragraph
boundary where possible, otherwise at a sentence boundary. **Training chunks must be cut exactly as at inference.**
**[FACTS §1.4]**

### 5.4 PairScorer

Run one forward pass each of the observer O (Qwen3-0.6B) and the performer P (Qwen3-1.7B). For each token t, store:
- log p and rank;
- for every (sampling model A, scoring model B) pair, μ_AB = Σ_v A(v) log B(v) and s²_AB = Σ_v A(v) (log B(v))²;
- 32 sampled-token log-probs;
- mean-pooled hidden states from 4 layers per model.

Because μ_AB sums over one vocabulary, the two models must share a tokenizer, as the Qwen3 pair does.

Add one more pass of the observer, with the text framed as its own chat reply (the assistant context). **[FACTS §1.5]**

### 5.5 Features

Feature groups: `zs`, `sty`, `probe`, `mprobe`, `lex` and `aux`. The CNN group `seq` was tested and rejected. A
training log of a run other than the shipped one showed 238 features. **[FACTS §1.6]**

- **zs:** log-likelihood, log-rank, entropy, LRR, GLTR buckets, Binoculars (both orientations), Fast-DetectGPT
  analytic (all 4 orientations), per-token curvature quantiles, Lastde and Lastde++, DivEye surprisal moments,
  spectral/autocorrelation of surprisal.
- **aux:** the assistant-context gain: how much more likely the aligned observer finds the text as its own reply
  than as a plain document.
- **sty:** sentence-length burstiness, lexical diversity, punctuation, formatting, function-word profile,
  sloppiness markers, LLM-vocabulary lexicons.
- **Typography features** were also adopted; their group and definition are not recorded.
- **lex:** data-driven lexicon log-odds, cross-fitted.
- **probe / mprobe:** cross-fitted linear probes on the hidden states.
  - `probe` is fitted on every AI row.
  - The "modern probes" (`mprobe`) are fitted on humans vs current chat models only:
    `MODERN_SOURCES = ("claude_gen", "frontier", "redteam")`.
  - In the ablation (an earlier model) the modern probes raised held-out TPR at the 1% threshold from 29% to 46%
    **[FACTS §1.7]**.

### 5.6 Meta-model

LightGBM over all features, with out-of-fold (OOF) meta scores from fold models **[FACTS §1.8]**.
- **colsample 0.5.** Which parameter is not recorded; read it as `colsample_bytree=0.5` **[new]**.
- **Folds:** five (the recorded default, `fit_eval(..., folds=5, cv="family")`). Each dataset family lies wholly
  inside one fold (§6.7). How families were assigned to folds is not recorded.
- **Essay weight:** stays at 1. Up-weighting essays was tested and reverted.
- **Reproducibility:** training is deterministic within a process but not across processes.

### 5.7 Calibration and verdicts

**Calibration:** Platt scaling, `LogisticRegression(C=1e4, max_iter=1000)` on the OOF meta score, with sample
weights. It gives the displayed equal-prior P(AI) ("AI-likeness"), and with it the 50% line between
"inconclusive" and "likely human-written". The three AI tiers come from the thresholds alone. **[FACTS §1.9, §1.11]**

**Verdict tiers** (thresholds in §7):
- "very likely AI-generated": above the 0.1%-FPR threshold;
- "likely AI-generated": above the 1% threshold;
- "possibly AI-generated / AI-assisted": above the 5% threshold;
- "inconclusive (within the range of human writing)": below that, while AI-likeness is at least 50%;
- "likely human-written": otherwise.

Each result also gives a human percentile: the share of human calibration texts that score lower.

### 5.8 Documents

Score a document as the **token-weighted mean of its chunk logits**. Thresholds are fitted on single chunks, so this
is conservative for long documents. **[FACTS §1.13]**

Also produce:
- per-sentence local P(AI) from a window model, for highlighting;
- optional TreeSHAP feature contributions. How the first build computed them is not recorded; LightGBM's
  `predict(..., pred_contrib=True)` gives them **[new]**.

Outputs: `prob_ai`, `logit`, `verdict`, `frac_chunks_flagged`, `human_percentile`, per-chunk results (`chunks`),
`sentences`, `top_features` (with explain), `profile`, `model`. **[FACTS §1.12-1.14]**

### 5.9 Interfaces

- CLI: `python -m detector.cli [--explain] [--json] [--profile school_essay] FILE...` (.txt, .md, .pdf, .docx, or
  `-` for stdin).
- Web UI on 127.0.0.1:8000.
- Python: `AIDetector("bundle").analyze(text, sentences=True, explain=False, profile=None)`.

An unknown profile raises ValueError: HTTP 400 in the server, an argparse error (exit 2) in the CLI.
**[FACTS §1.12, §1.15]**

### 5.10 Tests

Test:
- formula checks (for example **[new]**: Binoculars and Fast-DetectGPT against a brute-force computation on a toy
  vocabulary);
- chunking, normalisation and prose invariants (for example **[new]**: chunks are exact substrings; normalisation is
  idempotent);
- `threshold_at_fpr` **[new]**;
- profiles.

The first build had two test files:
- `tests/test_core.py`: formula checks and chunking/normalisation/prose invariants. Recorded test names include
  `test_sentence_windows_and_features`, `test_repeated_paragraphs_not_scored` and `test_stack_with_modern_probes`;
  no lines survive.
- `tests/test_essays.py`: 12 tests covering placeholder filling, ASAP decoding and tags, CV and held-out families,
  comparison helpers and joins, essay weighting, and profiles in the model, detector, server and CLI. Fragments are
  in `archive/recovered_code/tests/test_essays.py.fragments.md`.

### Not recorded: choose each before it is first needed and write it down

Judge any later change on OOF data only. Held-out batches never change once written to `SPLITS.json` (before
generating, §6.4). Assign the folds once, before the first training run of M4, over every family that model A or
model B trains on (A simply has no rows in the frontier families), and never move a family after that. A family
added later (§10) goes to the fold with the fewest training rows at that point **[new]**.

| item | suggested starting point [new] |
|---|---|
| Which 4 hidden layers | evenly spaced through the network, e.g. at about 1/4, 1/2 and 3/4 of the depth, plus the last layer |
| How the 32 sampled-token log-probs are drawn | one reading: 32 tokens sampled from the sampling model's distribution at each position and scored by the scoring model, as in sampling-based Fast-DetectGPT; document whatever is chosen |
| Probe regulariser / solver | L2 logistic regression on standardised pooled states, C by inner CV within the training folds |
| LightGBM settings other than colsample 0.5 | library defaults plus early stopping on inner folds; tune only on OOF |
| How families are assigned to the five folds | balanced by row count, with a fixed seed |
| `balanced_weights` | equal total weight per class, and within a class equal weight per dataset family, capped so that no family dominates |
| Sentence window model | not recorded; e.g. a logistic model on features of short sliding windows of sentences |
| LLM-vocabulary lexicon lists, typography features | compile anew from training data only and document them |
| `h`, build_corpus's text hash (also used for the essay chunk choice and placeholder filling); which value of `h(raw200) % 4` means test; ELLIPSE's hash rule; `gen_split`; `dedup_key` | e.g. `h(s) = zlib.crc32(s.encode())`, test when `h(text[:200]) % 4 == 0`, the same rule for ELLIPSE |
| `MAX_TOKENS` / `MIN_WORDS` of the corpus builder | 256 tokens as at inference; minimum length equal to the 50-word abstention rule |
| Held-out generation batches (`TEST_BATCHES`) | choose before generating (§6.4). The first build's test batches and their held-out flags are in `archive/results/by_test_set.csv`; the fullia batches, subjects, styles and models are in `archive/results/docs_fullia.csv` |

**M1 deliverable:** the package and passing tests, pushed. Smoke test: score a few texts end to end with an untrained
stub.

---

## 6. Milestones M2-M3: data

### 6.1 Rules

- **Untrusted downloads.** Clone or extract each into its own new directory under `data/raw/`, never run code from
  it, and run Python that reads it with `python -I`.
- **Provenance.** Record every source in `_provenance.tsv`; documents by private people only in the anonymised form
  of §3.
- **Licences.** Check each one **[DATA_SOURCES §11]**, and never redistribute essays from these corpora.
- **What git ignores.** `.gitignore` ignores `data/raw/*` (except `_provenance.tsv`, `claude_gen/` and
  `generated/`) and the `.jsonl` files in `data/processed/`. Write every processed corpus as `.jsonl`, and keep
  feature files in `results/feats/`. Everything else under `claude_gen/` and `generated/` is committed except
  `*.log` files under `generated/`, so write rejected or private generations elsewhere under `data/raw/`. For
  anything else large, extend `.gitignore` before creating it.
- **Anonymity.** Anonymise documents written by private people (IB, student writing): "IB document 001", never an
  author or a repository name.

### 6.2 Public datasets (M2)

**[DATA_SOURCES §2-§4]** lists 36 public datasets, 11 frontier sources and the evaluation-only sets. Each comes with
a URL and today's HEAD where one is known. There is none for KarrAbstracts, AI-Humanizer-dataset, the ASAP-AES
copy or the edition of the six famous texts (§6.4), and none by design for the generated and anonymised sets.
- **Versions:** use the 5 recorded pinned commits (its §1) where they exist. Elsewhere, take today's HEAD and
  record it.
- **Kaggle:** the Kaggle pages could not be checked from the cloud machine, but only ASAP-AES lacks a known copy.
  - The first build took the competition's released test essays from GitHub (`scrosseye/AI-Detection-Student-Writing`,
    pinned `c56894d`).
  - It took DAIGT v2 from a GitHub copy, directory `LLM-AI-Generated-Text-Detection`. That directory is matched by
    name to `toshan07/LLM-AI-Generated-Text-Detection` **[DATA_SOURCES §1-§2]**.
  - For ASAP-AES, try Zenodo record 7641695 (`essays.xlsx`) or `alex-karev/ASAP` **[DATA_SOURCES §4]**. Otherwise
    the person downloads it from Kaggle into its own new directory under `data/raw/`. Record which copy was used.
- **UNVERIFIED sources** (KarrAbstracts, AI-Humanizer-dataset, some folder names) can be left out or replaced; write
  down what was done.

**Corpus rows** have the fields `id, text, label (0 human, 1 AI, -1 mixed), split (train / test / mixed), source,
subset, group, generator, domain, variant, meta`. Mixed rows are for evaluation only **[FACTS §2.1]**.

**Chunks per document:** store one chunk, cut as at inference. For long Claude-written and red-team documents, add
the further chunks as extra rows with the same split and group, skipping a chunk that shares more than half its
words with the stored one **[FACTS §1.4]**.

**Data audit, before training** **[FACTS §2.7]**:
- verbatim-human rows labelled AI;
- chunking artefacts;
- document-level train/test overlap.

**Manual exclusions.** The first build excluded 88 rows by hand (`data/processed/manual_exclusions.json`), in five
categories **[FACTS §2.7]**:
- RaidarLLMDetect News rows, whose labels are mixed upstream;
- SlopBench "classics" items whose AI text derives from public-domain human text;
- yt-script human scripts S016-S018, which describe 2025 events although dated 2023;
- SlopBench human college essays that duplicate Liang et al.'s essays;
- one chunk artefact that failed the contiguity check (`SeqXGPT:d3997a0d:27087:c`).

These exclusions came from error analyses of interim models. The 22 of the first batch were made after looking at a
held-out error dump, and they removed the only two held-out humans above that model's 1% threshold
**[FACTS §2.7, §6.5]**.

Re-apply a category only when the rebuild's own audit confirms the label error without looking at scores (for
example by a duplicate check or the dates in the text) **[new]**. Write a reason for every row.

### 6.3 School essays

Follow the recorded construction of `corpus_essays.jsonl` **[FACTS §2.2-§2.3]**.

**Sources:** PERSUADE 2.0 via DAIGT and OUTFOX, ELLIPSE, and the AI essays of DAIGT, OUTFOX and GEDE.
- GEDE's `database/gede_answers.jsonl.gz`, which the first build read, is not in the repository today. Today's
  README puts the data in a SQLite database in `database/`. Export the answers from it with `python -I`, without
  running the repository's code, and record how. `dataset/mixed_dataset_ids.txt` is still there
  **[DATA_SOURCES §2]**.
- Fill placeholders such as Generic_Name consistently.

**Splits:**
- DAIGT rows split by a text hash (`h(raw200) % 4`), ELLIPSE by build_corpus's hash rule;
- grouped units are OUTFOX essay ids and GEDE question ids;
- OUTFOX essays used by the splice evaluation set are moved to test, so build the splice set first (§6.6);
- no GEDE test row from a question that has training rows;
- GEDE comparison-set question groups (`dataset/mixed_dataset_ids.txt`) are moved to test, unless an earlier corpus
  already trains on them;
- no new row that shares text with an earlier corpus. When indexing the essay rows of other corpora by 8-word
  shingles, count their 'mixed' rows as test.

**Rows and output:** each essay stores one random chunk (`random.Random(h(rid)).randrange(len(chunks))`). Shuffle the
output with `random.Random(1234)` and write it atomically.

**Filtering:** filter only against the corpora that come before `corpus_essays` in the training corpus list. The
first build's 15-corpus order (`final_train.CORPORA`) is in **[FACTS §2.1]**. Fix the rebuild's order in one place,
so that a rebuild is byte-identical.

In the first build's order, most generated corpora (corpus_v3 with generated text, corpus_r9, corpus_redteam,
corpus_extra, ...) come before `corpus_essays`. corpus_r13 and corpus_extra_r13 (rounds 13-14, including the 24
Claude-polished human essays) come after it **[FACTS §2.1-§2.2]**.

Under §11 the rebuild makes `corpus_essays` in M2 and the generated corpora in M3. So list the public corpora first,
then `corpus_essays`, then the generated corpora, each filtered only against the corpora before it **[new]**.

As in the first build, the shared-text filter (filter (c) in **[FACTS §2.3]**) then cannot see Claude's polished
copies of human essays. So polish only test-split human rows that are in no frozen evaluation set **[new]**. In the
first build, five ELLIPSE evaluation essays were the originals of polished mixed rows in corpus_r13
**[FACTS §2.2, §2.8]**.

### 6.4 Text generated for the project (M3)

The first build's Claude-written texts are lost and cannot be downloaded **[FACTS §2.2; DATA_SOURCES §8]**. They were
written by Claude Opus, Sonnet and Haiku 5.5 and Fable 5.1, in rounds r1-r14:
- **Genres:** IB coursework, university, web, general, and school essays (grades 6-12, English learners,
  IB/high-school, college course papers, essays for the ASAP prompts).
- **Styles:** default, student voice, "humanized", casual, "notes to prose".
- **Extras:** paraphrase attacks, and human texts polished by Claude (the mixed class).

#### Regenerating them [new]

**Writers.** Have subagents of different models write the documents.
- Claude Code's Agent tool takes a `model` alias; the docs on 2026-11-30 listed `opus`, `sonnet`, `haiku` and
  `fable`. Check what this Claude Code version accepts.
- An alias runs the version it points to, except that an alias of the parent conversation's own family runs the
  parent's version (e.g. `opus` under an Opus session). `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` and an
  `availableModels` allowlist can override the choice. Store the **exact model ID** that wrote each document, not
  the alias.
- To pin a version, define writer subagents in `.claude/agents/` with a full model ID in their `model` field, and
  start them without the Agent tool's per-call `model` parameter: that parameter takes only an alias and overrides
  the `model` field. Check that `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` is not set. `/tasks` names the model each running subagent uses: ask the person to check it on the first batch.

**Prompts.** Vary them the way real users ask (a student's assignment brief, a rubric, a word limit), and record
every prompt.
- Some prompts embed human text: few-shot example essays, a human essay to polish, a document to imitate. For those,
  the committed record stores the source row's id and the sha256 of the embedded text, not the text itself.
- Keep the full inputs in `data/raw/claude_gen_inputs/`, which git ignores.

**Storage.**
- One JSON file per document under `data/raw/claude_gen/<batch>/`: text, exact model ID, prompt (or ids), genre,
  style, batch, date.
- **Commit them:** generated text cannot be regenerated identically, so `.gitignore` re-includes this folder
  (`!data/raw/claude_gen/`).
- **Do not commit** texts that contain or closely follow a human document: the Claude-polished mixed class, and any
  generation rejected for copying its examples. Keep them in `data/raw/private_gen/` (ignored) and back that folder
  up outside the repository.
- Never polish or imitate an IB or student-writing document for a committed batch.

**Held-out batches.** **Before** generating, decide which whole batches are held out and write it to
`data/raw/claude_gen/SPLITS.json`. `archive/results/by_test_set.csv` lists the first build's Claude test batches and
their held-out flags:
- one or more test batches per model in rounds 10, 13 and 14 (round 14: the four ASAP batches); every batch listed
  here is held out except `r2_opus_paraphrase` (below);
- one or two test batches in rounds 2, 5 and 11;
- four whole batches without a round in their name (`opus_toklit`, `haiku_general`, `sonnet_psycharts`,
  `fable_humanities`);
- `r2_opus_paraphrase`, which counts as in-distribution because it was generated from training text
  (`SEEDED_FROM_TRAIN`).

**Evaluation-only sets:**
- complete IB documents (39 in the first build, `fullia`; batches, subjects, styles and models in
  `archive/results/docs_fullia.csv`);
- human texts polished by Claude (the mixed class);
- Claude essays on the ASAP prompts (48).

**Balance.** The first build's AI training rows were 45% Claude, and 37% were written by the project itself
**[FACTS §2.2, §6.4]**. Keep that mix until the parity verdict (M5), so that the comparison is like for like.
Rebalancing is §10 item 3.

#### Red-team texts

Evasion texts written by Claude agents under 10 strategies, all named in `archive/results/redteam.csv`:
- burstiness
- esl_persona
- mixed_register
- narrative_frame
- noise_injection
- outline_expand
- persona_teen
- self_paraphrase
- style_mimic
- vocab_scrub

There were 177 texts, in round r1 (80) and round r2 (97). The first build held out mixed_register, narrative_frame and
outline_expand in both rounds, plus 3 of r1's style_mimic texts: 54 held-out texts. The prompts are not recorded.

Hold out whole strategies, and never train on a red-team text that imitates a test-split human document
**[FACTS §2.2-§2.3]**. Store them as Claude batches **[new]** under the storage rules above, e.g.
`data/raw/claude_gen/redteam_<round>_<strategy>/`; the first build kept them in `results/redteam/`.

#### Own texts and famous texts (evaluation)

- **Own texts:** 34 short texts Claude writes for the test, in three sets of 12, 12 and 10, of 144-584 words.
  Genres include IB IA sections, TOK, emails, stories, news and essays, in default, student, casual and humanized
  styles. The first build's file names, which encode genre and style, are in `archive/results/own_texts.csv`.
- **Famous texts:** 6 public-domain passages, an opening and a middle passage each of *Pride and Prejudice*, *A Tale
  of Two Cities* and Federalist No. 10. The edition is not recorded **[FACTS §3.2; DATA_SOURCES §4]**.

#### Few-shot student imitations (evaluation set)

Four small local models (Llama 3.2 3B Instruct, Granite 4.1 3B, SmolLM3 3B, Qwen3.5 4B; 4-bit GGUF) served by
llama.cpp `llama-server` **[FACTS §5]**. The settings are recorded. The generator code, the prompt text, how the
example essays were picked, the llama.cpp version and the SmolLM3 Docker tag are not.
- **Prompt:** raw `/completion`, without a chat template. Three training-split PERSUADE essays on one of the ten
  PERSUADE prompts the Kaggle test does not use, each cut at a paragraph boundary, then "Essay 4:".
- **Sampling:** temperature 1.0-1.6, min_p 0.05, top_k 0, top_p 1.0. `gen_fewshot.py --seed` 201-204 (one per
  model); request seed = seed × 1000 + i; 50 essays per model.
- **Rejection:** an essay that copies its examples (≥ 25 shingles shared with one example, or > 10% overall), has
  under 120 words, or starts another essay. 185 of 200 were accepted.

Training on these essays was tested and rejected, so they are an evaluation set.
- **Where to store them:** under `data/raw/generated/fewshot/<model>/`, which is committed. The recovered scripts
  write to `data/raw/fewshot_gen/`, which `.gitignore` now ignores, so change that path when reusing them.
- **What stays out of git** (as in the first build): the run and server logs, which `.gitignore` already ignores
  (`data/raw/generated/**/*.log`), and the generations rejected for copying their examples. The first build left
  those in the model folder with one `.gitignore` line each. Write them instead to
  `data/raw/private_gen/fewshot/<model>/` (ignored) **[new]**, and count them when deciding whether a model is
  finished (the recovered `resume_fewshot_gen.sh` counts only the `.json` files in the model folder).
- **Other vendors' generations** go under `data/raw/generated/<model>/` too.

### 6.5 Human hard negatives, IB documents, textbook

- **Pre-ChatGPT student writing** comes from git-dated GitHub repositories: school reports, NEA write-ups, lab
  reports, ESL writing. These are the human class's hardest negatives, so the set stays **one CV family**.
  Splitting it by author raised held-out FPR at the 1% threshold from 0.1% to 4.0% (an earlier model)
  **[FACTS §1.10, §2.2]**.
- **Public IB IAs, EEs and TOK essays** are for evaluation only. The first build had 118 pre-ChatGPT and 32
  post-2022 documents. The post-2022 ones are of unknown authorship: reported, not used as ground truth.
- **Search again for both.** The source lists are lost, but the method is partly recorded **[DATA_SOURCES §9]**:
  GitHub repository search pages, used only to get repository names.
  - IB queries looked like `"extended essay"` and `IB language:TeX IA`.
  - Student-writing queries looked like `"lab report" language:TeX`.
  - The `pushed:<2022-11-30` restriction is recorded for the student-writing search. The IB set also held 32
    post-2022 documents, so not all of its search was date-limited.
  - Use the restriction for pre-ChatGPT documents, keep the git-date evidence for each document in
    `data/raw/_private_sources.tsv` (§3), and anonymise.
- **OpenStax textbook sections from before 2022-11** (79 in the first build) are edited human prose, for evaluation
  only.
  - Their ids (`openstax:<book>:<module>`) and titles are in `archive/results/docs_textbook.csv`: 8 per book, 7 from
    Introduction to Philosophy.
  - They come from the 10 `openstax/osbooks-<book>` repositories in **[DATA_SOURCES §4]**. Take them from a commit
    dated before 2022-11 and record it; the first build's commit is not recorded.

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
- own and famous texts (§6.4)

**splice:** OUTFOX essays with sentence-level AI spans (`splice_eval.jsonl`: ids `splice:<n>` matching OUTFOX essay
groups `outfox:<n>`, label -1, character `ai_spans`; scored for sentence-level AUROC). Its builder `make_splices.py`
is lost and its construction is not recorded. Define it in a decision file and build it before `corpus_essays`
(§6.3) **[new]**.

**Freeze each set's ids** in `data/processed/eval_<set>_ids.json` the first time it is built, and commit the list,
using anonymised ids for IB and student documents.
- Public sets are frozen in M2. asap gets two lists so that no frozen list changes: its human side in M2
  (`eval_asap_human_ids.json`), its Claude side in M3 (`eval_asap_claude_ids.json`) **[new]**.
- fullia, fewshot, the own and famous texts and the Claude-polished mixed class are frozen in M3.

**Overlap rules:**
- **persuade / ellipse:** an essay is rejected if it shares 3 or more 8-word shingles with a row of the indexed
  essay datasets.
- **kaggle:** an essay is excluded if any corpus row has at least 50% of its shingles in it.
- **Shingles** are lower-cased `\w+` tokens in 8-word windows, hashed with crc32 **[FACTS §2.6]**.

### 6.7 Splits, CV families and held-out rows

**[FACTS §2.3-§2.5]**
- **CV families.** Folds are built from whole dataset families (§5.6).
  - `school_essays` is one family: the four `ESSAY_SOURCES` (ELLIPSE-Corpus, LLM-AI-Generated-Text-Detection,
    OUTFOX, Assessing-LLM-Text-Detection-in-Educational-Contexts), the round-13 PERSUADE/ELLIPSE Claude batches and
    any `fewshot_gen:` groups.
  - Student writing is one family too.
- **Held-out rows.** A test row is held out when no training row shares its `heldout_family` and its subset is not
  in `SEEDED_FROM_TRAIN`.
  - `heldout_family` is computed from `group`, else `source`. Unlike the CV family, it keeps each `claude_gen` batch
    separate.
  - Other test rows are in-distribution. **Held-out numbers are the headline.**
- **Generated text:** whole batches or sources are held out, except HumanizerBench, which is split by tool.

**M2/M3 deliverables:** download and build scripts, `_provenance.tsv`, frozen id lists, the generated texts, and a
data report (counts by split, family and generator; overlap scan). Push each as it is finished.

---

## 7. Milestone M4: features, training, calibration, thresholds

- **Before the first training run,** write and commit `docs/decisions/001-parity.md` (§9). The training report
  already contains held-out results.
- **Extraction.** Extract features for every corpus row with resumable `.part` streams, and run a coverage check
  after merging.
  - The first build's shipped training log left out 2,198 AI training rows and 1,096 human and 1,047 AI test rows
    "without features", for reasons that are not recorded **[FACTS §2.1, §7]**.
  - This time, abort on any missing row, or log every exclusion with its reason.
- **Training:** fit with family CV and OOF meta scores (§5.6), then calibrate (§5.7).
- **Thresholds:** compute them from OOF scores of training humans, the same rule as the first build **[FACTS §1.10]**.
  The recovered `threshold_at_fpr` (§5) is below. A text is flagged when its score is strictly above the threshold
  (`>`) **[FACTS §1.10]**.

```python
def threshold_at_fpr(human_scores, fpr):
    s = np.sort(np.asarray(human_scores))
    k = int(np.ceil((1 - fpr) * len(s))) - 1
    return float(s[min(max(k, 0), len(s) - 1)])
```

  Add a guard **[new]**. Abstained documents have logit None: passed as is, `np.sort` raises TypeError; converted to
  float, None becomes NaN, which sorts last and still counts in n. Drop abstentions before the call, convert with
  `s = np.sort(np.asarray(human_scores, dtype=float))`, and require finite scores and `0 <= fpr < 1`:

  `if len(s) == 0 or not np.isfinite(s).all() or not 0 <= fpr < 1: raise ValueError(...)`

- **Picking each tier's threshold** (`pick_thresholds`, recovered verbatim): for each target FPR (0.001, 0.01, 0.05),
  take the **highest** threshold over "all training humans" and each reference set with at least 100 texts, and
  record which set set it.
  - The reference sets are "student writing" (pre-ChatGPT coursework) and "school essays".
  - The first build's defaults were 6.68 / 5.46 / 4.15, all set by student writing. Its pooled thresholds were
    6.38 / 3.60 / 1.05.
  - At the 1% tier, pooled thresholds would have flagged 7.0% of OOF student writing, against 0.96% for the
    student-safe ones **[FACTS §1.10]**.
- **Per-subset check:** after training, report for every human subset the share of OOF scores above each threshold.
  This finds hard populations and mislabelled data; the first build found the RaidarLLMDetect News problem this way
  **[FACTS §1.11]**.
- **`school_essay` profile** (opt-in, grade 6-12 and English-learner essays): drop the student-writing reference. It
  is not meant for college, university or IB coursework **[FACTS §1.12]**.
- **Bundle:** write it with `SCHEMA_VERSION` and a fingerprint, plus a report JSON with the OOF, in-distribution and
  held-out results.

**Models A and B:** train A without the 2025-26 frontier data, to measure transfer to unseen vendors, and B with
it, for shipping **[FACTS §5]**.

**Repeats:** repeat each training as a separate process, at least 2 runs. Five retrains of the first build's
configuration spanned 66.2-72.2% 'likely' on held-out data **[FACTS §3.1]**. Decide in `001-parity.md`, before
training, which run becomes `bundle/` (e.g. run 1), and report every run **[new]**.

**M4 deliverables:** `001-parity.md` (committed before training), extraction and training scripts, and the reports
(JSON/CSV), pushed. The bundle and features stay out of git; the scripts regenerate them.

---

## 8. Milestone M5: evaluation protocol

1. **Three views, always kept apart:** OOF (training data, family CV), in-distribution test, and **held-out test**
   (the headline).
2. **Report-only sets.** No design decision looks at them; score them once per milestone, after the decisions.
   - For the rebuild: kaggle, persuade, ellipse, asap (both sides), fewshot, fullia, ib, textbook, splice, the own and
     famous texts, and the report-only subset of the §10.1 text (whole models, chosen before generation and recorded
     in its decision file).
   - In the first build, at least 30 trained variants were scored on held-out rows before the configuration was
     fixed, and many decisions looked at held-out results **[FACTS §6.5]**. This time, decisions use OOF data only.
3. **Contamination check** before reporting any set. Count the documents that share at least 3 and at least 10
   8-word shingles, and at least 30% of their shingles, with any training row, as the 2026-11-07 audit did. Then
   recompute without the documents that share at least 3. The cut-off matters: dropping them took the first build's
   Kaggle 'likely' rate from 8.9% to 5.1% **[FACTS §6.2]**.
4. **Matched-FPR numbers** use `threshold_at_fpr` only, never an interpolated quantile.
5. **Score caches** live in `results/docs_eval/<set>__<bundle tag>.json` and carry the bundle fingerprint; refuse a
   cache from another bundle.
6. **Comparisons with other detectors** use the same items, scored whole through the production API. The published
   outputs of other detectors are listed in **[DATA_SOURCES §5]**. Two baselines run locally **[FACTS §4; DATA_SOURCES §6]**:
   - **Desklib AI Text Detector v1.01** (`desklib/ai-text-detector-v1.01`; revision `5fdea974cd42` was HEAD on
     2026-11-30).
     - Model: DeBERTa-v3-large with attention-masked mean pooling and one linear unit. P(AI) = sigmoid on the first
       768 tokens; threshold 0.5.
     - Its config names a custom class (`DesklibAIDetectionModel`), and its weights are stored under `model.` with a
       one-unit `classifier`. A stock transformers class does not load them: the base class initialises every weight
       at random with only a logged warning that is easy to miss, and the sequence-classification class fails to
       load.
     - Define the class in our code as its model card does (DeBERTa-v2 `AutoModel.from_config` as `model`, mean
       pooling, `nn.Linear(1024, 1)` as `classifier`). Load `model.safetensors` strictly, and assert that no key is
       missing or unexpected **[new]**.
   - **OpenAI's RoBERTa GPT-2 output detector** (`openai-community/roberta-base-openai-detector`, revision
     `6cba99c003b7`): first 510 tokens, softmax index 0 ("Fake"), threshold 0.5. Load it with
     `use_safetensors=True` **[new]**.
   - Never pass `trust_remote_code=True`. Baseline caches carry a sha of the scored text and a `complete` flag; label
     partial runs.
7. **Small samples:** with 27-46 documents per model, a rate is uncertain by about ±10-15 points **[FACTS §6.3]**, and
   up to about ±18 for a rate near 50% with 27 documents. Report the counts and Wilson intervals **[new]**.
8. **Audit (M6):** repeat the 2026-11-07 audit on the rebuild **[FACTS §6]**: contamination, per-model detection,
   generalisation, test-set reuse, models and tools. Have an independent verifier recompute each claim.

---

## 9. What the first build achieved (targets)

These are from the shipped model, fingerprint `c32bc1473da2a6ec` **[FACTS §3-§4]**. Sets built from public data
(marked P) can be compared directly with the rebuild, but their frozen id lists are lost: selections that depend on
the corpus or on the copy used (Kaggle, PERSUADE and ELLIPSE humans, ASAP) are re-derived by their rules and may
differ slightly. Sets that depend on regenerated or re-collected texts (marked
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
| own texts (34) and famous public-domain texts (6), R | own: 26 likely or very likely, 7 possibly, 1 inconclusive; famous: all likely human |

Where the first build fell short **[FACTS §4.11, §6.3]**:
- At its operating point, some commercial detectors catch more AI text at the same or a slightly higher FPR:
  GPTHumanizer 96.0% at 0%, GPTZero 99.6% at 2.2%, Pangram 98.0% at 2.0%.
- Base-model student imitations (the Kaggle PaLM 2 / Gemini essays) mostly score like human essays.
- Gemini is the weakest family.
- Most current flagship models were never tested.

### Proposed parity criteria [new]

Copy these to `docs/decisions/001-parity.md`, adjust them and commit the file before the first training run of M4,
never after. The rebuild reaches parity when **both** separately trained runs of model B (the first two runs, if
more are made) meet all four:
1. Held-out chunk AUROC ≥ 0.99.
2. At the default thresholds, on every public human set in the table (ASAP, PERSUADE, ELLIPSE and Kaggle humans;
   Liang, SlopBench, Russell and bench2026 humans), no document is flagged 'likely' and at most 0.5% are flagged
   'possibly'.
   - The same holds on the re-collected pre-ChatGPT IB documents and textbook sections.
   - The school_essay profile is reported, not judged.
3. AUROC no more than 0.01 below the first build on Kaggle (0.919), Russell (1.000), bench2026 (0.9996) and SlopBench
   (1.000).
4. 'Likely' detection on the bench2026 and Russell AI texts no more than 10 points below the first build (89.4%,
   73.3%).

**Parity is a verdict, not a design input.** Write in `001-parity.md`, before training, what follows a failure (for
example: record it and continue with §10 in its fixed order). Do not choose a change because of which report-only or held-out
set failed. Any change gets a new decision file whose criteria use OOF data only, and is never re-tuned on the
report-only sets (§8.2) or the held-out rows. If a report-only set is ever used to pick a change, say so in the
decision file and stop calling that set report-only.

---

## 10. Improvements after parity (M7 onward), in priority order

Each item gets a `docs/decisions/` file whose criteria use OOF data. Report the held-out and report-only sets
afterwards.

1. **A test set of the current top models.**
   - The 2026-11-07 audit found that one OpenRouter key covers all ten vendors it considered. Its estimate: about $80
     at listed prices (about $85 with the fee) for 300 documents from each of about 31 current models, before
     reasoning tokens **[FACTS §6.6]**. Re-check the catalogue and prices, and get the user's approval before
     spending.
   - The user creates the key and sets it as an environment variable (e.g. `OPENROUTER_API_KEY`) before starting
     `claude`, or writes it to `.env` (§3). It is never pasted into the chat.
   - **Prompts:** a fixed prompt bank centred on school essays and coursework, with web and fiction for contrast.
   - **Splits:** before generating, choose the whole models that form the report-only subset. The rest may be used
     for training (item 3).
   - **Storage:** under `data/raw/generated/<model>/`, committed, with the request body (model id, prompt, sampling
     settings) and the response's model and provider fields. Never store headers or the key.
   - The flagships with no test text in the first build are listed in **[FACTS §6.3]**.
2. **Gemini coverage.** The first build had no whole-document test of any 2024-26 Gemini. Gemini was its weakest
   family on chunks (68.8% likely; 2.0 Flash 34.8%) and in OOF fiction (17/42) **[FACTS §8]**. Add training and
   test text from current Gemini models.
3. **Rebalance training away from Claude [new].**
   - Claude was 45% of the AI training rows **[FACTS §2.2]**. Add text from other vendors (item 1), holding out
     whole models.
   - The first build's recorded step was to add training text for weak families: Gemini, DeepSeek, Kimi
     **[FACTS §8]**.
   - A vs B could not test the Claude share, because model A kept all 4,278 project Claude rows **[FACTS §6.3]**.
   - `archive/results/experiments.csv` records runs without any Claude training (`no_claude_training`: Claude test
     TPR at the 1% threshold 4.55%, against 69.56% for `features=all` in the same table) and without one Claude model
     at a time (`leave_out_claude-*`). They report detection of Claude-written test text only (their bench2026 and
     frontier columns are empty), and which training configuration they used is not recorded. No test of a reduced
     Claude share is recorded.
4. **Bigger or better reader models on the GPU.**
   - Try a larger observer/performer pair that shares a tokenizer, judged on OOF criteria written in its decision
     file.
   - Base models are reachable now (e.g. Qwen3 `-Base` checkpoints). An alignment-imprint feature (aligned vs base
     log-likelihood) could replace the assistant-context gain **[new]**. The first build used the gain as a proxy because no
     base model was reachable **[FACTS §1.6]**.
5. **A fine-tuned encoder classifier as one more stack member** (DeBERTa-v3-style).
   - This was not a recommendation of the first build.
   - For: Desklib separates the Kaggle essays better (AUROC 0.974 vs 0.919) and caught all few-shot imitations.
   - Against: it flagged 8.5% of Kaggle humans, 53.8% of TOEFL essays and 66% of Russell's human articles
     **[FACTS §8]**.
   - Adopt it only if OOF human false-positive criteria written in its decision file hold, for example per human
     subset (§7).
6. **Student-imitation essays.** Training on few-shot essays did not help; the recorded follow-up was "more or
   different few-shot data" **[FACTS §5, §8]**.
7. **More human false-positive sets for school essays.**
   - PELIC (learner writing, CC BY-NC-ND 4.0) and W&I+LOCNESS were blocked for the first build but answer now
     **[DATA_SOURCES §10]**. Check their licences.
   - PELIC's text files are Git LFS objects: install Git LFS and run `git lfs pull` at the pinned commit `c4526ba`.
8. **RAID**, through the HF dataset `liamdugan/raid`. Submitting to its public leaderboard is a public pull request,
   so it is the user's decision.
9. **New stories from current flagships** (lechmazur `stories_wc/`, EQ-Bench). Caution: lechmazur and EQ-Bench were
   **training families** in the first build. Their new stories are in-distribution unless those families are kept
   out of training.
10. **The essay-profile trade-off:** sensitivity against false positives on unseen writer populations
    **[FACTS §6.4]**.

---

## 11. Milestone plan

Push after every new script, data build, model report or evaluation result, and at the end of each stage.

| stage | work | deliverables |
|---|---|---|
| M0 | hardware check, environment, reader models, secrets deny rule (§3-4) | `docs/ENVIRONMENT.md`, `requirements.lock.txt`, `pyproject.toml`, `.claude/settings.json`, the model rows of `_provenance.tsv` |
| M1 | `detector/` package and tests (§5) | code and passing tests |
| M2 | public data, public corpora (splice before `corpus_essays`), audit, frozen ids of the public sets (§6.1-6.3, 6.5-6.7) | scripts, `_provenance.tsv`, id lists, data report |
| M3 | generated text: Claude documents, red-team, own texts, few-shot set (§6.4); their extra chunks (§6.2); frozen ids of fullia, fewshot, own and famous texts, the mixed class and the asap Claude side; the data audit re-run over all corpora | `data/raw/claude_gen/`, `data/raw/generated/`, `SPLITS.json`, id lists, updated data report |
| M4 | parity criteria, features, models A and B, calibration, thresholds, profiles (§7) | `docs/decisions/001-parity.md` (before training), reports; bundle regenerable by script |
| M5 | evaluation on every set, comparison with other detectors, parity verdict (§8.1-8.7, §9) | `docs/RESULTS.md`, `docs/COMPARISON.md`, CSV/JSON |
| M6 | audit with independent verification (§8.8) | `docs/AUDIT.md` |
| M7+ | improvements (§10), one decision file each | decision files, updated reports |

---

## 12. Pitfalls the first build hit

**[FACTS §7]**
- **OOM kills** ended model servers without saying why; the client saw only `RemoteDisconnected`. Size concurrent
  model processes to RAM and VRAM (the first build allowed at most 3 on 16 GB), check `dmesg` or the system log, and
  make every job resumable.
- **pgrep/pkill self-match.** A pattern in the same command line matched its own wrapper. Kill by PID.
- **Interpolated quantiles** overstated matched-FPR results. Use `threshold_at_fpr`.
- **Adoption on overstated evidence.** Essay weighting was adopted on its own test splits, then reverted. Write the
  criteria first and judge generalisation.
- **Wrong model's numbers.** Previous-model numbers were once reported as current. Fingerprint every cache.
- **Unreproducible corpus build.** A builder read corpora added later. Filter only against earlier corpora and check
  that a rebuild is byte-identical.
- **Stale features.** Extraction skips ids it has already seen, so features of changed text could be reused. Save
  the rows the features were made for and compare them before running.
- **Claims without checks.** "Shares no text with any corpus row" was false, and two README checks found 26
  problems. Verify every number against the data files.
- **Wrong commands in docs.** Brace lists such as `--set {a,b}` broke argparse. Use one set or detector per run.
- **Total loss.** Push after every step, and keep generated text in git.
- **New on this PC [new]:**
  - a venv activation does not last between Claude Code commands (§4.2);
  - `python -I` cannot import the package unless it is installed (§4.2);
  - a custom-class checkpoint such as Desklib loads with random weights if loaded with a stock class (§8.6).

---

## 13. Where to find things

| topic | where |
|---|---|
| every recorded setting | `archive/docs/FACTS.md` §1 |
| code that survives (verbatim parts and fragments) | `archive/recovered_code/INDEX.md` |
| data composition, splits, CV families, evaluation sets, exclusions | FACTS §2 |
| final results, previous model | FACTS §3; `archive/results/headline.csv`, `by_test_set.csv`, `human_fpr.csv` |
| single published zero-shot detectors (Binoculars, Fast-DetectGPT, Lastde, ...) run with the same reader models on the corpus test rows | FACTS §3.2; `archive/results/baselines.csv` |
| same-item comparisons (Liang, ASAP, PERSUADE/ELLIPSE, Kaggle, few-shot, SlopBench, ELLIPSE nine detectors, GEDE, Russell, 2026 benchmark) | FACTS §4; `archive/docs/COMPARISON_final2.md`; `archive/results/comparison.csv`, `essay_sets.csv` (per-set rates, with Desklib and OpenAI RoBERTa columns), `kaggle_generators.csv` (per-generator AUROCs) |
| experiments adopted and rejected, with numbers | FACTS §5; `archive/results/experiments.csv` |
| overfitting / contamination audit, per-model tables | FACTS §6 |
| operational lessons | FACTS §7 |
| open problems | FACTS §8 |
| URLs, commits, licences of all data and models | `archive/docs/DATA_SOURCES.md` |
| red-team, own texts, IB, textbook, fullia document results | `archive/results/redteam.csv`, `own_texts.csv`, `docs_ib.csv`, `docs_textbook.csv`, `docs_fullia.csv` |
| the first build's README and reproduce commands | `archive/docs/README_final.md` |

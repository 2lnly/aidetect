# Fact sheet: the first AI-text detector build (lost), for whoever rebuilds it

Written 2026-11-30 from the two sources that survived the deletion of the cloud machine that held
`/home/user/ai-detector` (nothing was ever pushed) [T:1016] [T:1055]:

* **[S]**: the conversation summary written at compaction on 2026-10-28 (`session_summary.md`).
* **[T:n]**: record `n` of the transcript dump (`transcript_dump.txt`, headers `===== [n] ...`), which covers
  2026-10-28 12:47 UTC to 2026-11-30 and nothing earlier [T:1031].

Conventions:

* Every fact carries its source. A number from a tool result cites the TOOL_RESULT record; code or text that only
  appears in a command cites the TOOL_USE record.
* "Shipped model" = the bundle with fingerprint `c32bc1473da2a6ec` (`./bundle`, report `results/reports/final_B.json`,
  written 2026-10-27 17:25 UTC) [S] [T:209] [T:714]. "Previous model" = `results/bundle_B_r12` (October 22) [S] [T:65].
* Where sources disagree, the latest verified value is given and the conflict is noted ("Conflict:").
* **Not recorded** means the surviving sources do not contain the value; it must be re-decided, not guessed.
* Tier names: "very likely" = above the 0.1%-FPR threshold, "likely" = above the 1% threshold (counts "very likely"
  too), "possibly" = above the 5% threshold (counts the two above) [T:65] [T:71] [T:825].
* Related recovered files (not used as sources here): `archive/docs/README_final.md`, `COMPARISON_final2.md`,
  `DATA_SOURCES.md` (URLs, commits, licences), `archive/recovered_code/`, and `archive/results/*.csv` (exports of
  the results dashboard).

---

## 1. Architecture and every stated hyperparameter or rule

### 1.1 Environment and models

| item | value | source |
|---|---|---|
| Python env | micromamba env `/opt/aienv`: Python 3.12, PyTorch 2.14 CPU/MKL, transformers 5.x, scikit-learn, LightGBM | [T:71] |
| Machine of the first build | 4 CPU cores, about 15-16 GB RAM, no GPU (`nvidia-smi` not found) | [T:286] [T:586] [T:977] |
| Observer model O | Qwen3-0.6B (`models/qwen3-0.6b`) | [S] [T:65] [T:163] |
| Performer model P | Qwen3-1.7B (`models/qwen3-1.7b`) | [S] [T:65] [T:163] |
| Model download | Docker Hub `ai/qwen3` OCI artifacts via `scripts/oci_pull.py`, because huggingface.co was not reachable then | [T:71] |
| Feature extraction call | `scripts/extract.py --observer models/qwen3-0.6b --performer models/qwen3-1.7b --max-tokens 256 --threads 2` | [T:163] [T:286] |
| Assistant-context extraction | `scripts/extract_assistant.py`, observer only, `--max-tokens 256` default, `--threads 1` default (runs used 2), `--shard i/n` by stable id hash, `--merge`, `--also-done`, `--follow` | [T:604] [T:168] |
| Bundle schema | `SCHEMA_VERSION = 3` ("bump when fitted attributes change meaning; AIDetector warns on a mismatch") | [T:460] |

### 1.2 Normalisation (before anything else)

* NFKC; HTML line and paragraph breaks normalised; zero-width characters inside words, odd spaces and
  Cyrillic/Greek look-alike letters inside Latin words are normalised and **flagged as evasion attempts**; genuine
  Greek symbols, Cyrillic words, emoji joiners, BOMs and soft hyphens are left alone [T:65].
* Training rows containing `<br>`/`<p>`/`&nbsp;` were rebuilt the way inference sees them (`scripts/fix_html_rows.py`,
  ids `<id>:h`) [T:71].

### 1.3 Prose filter and abstention

* Not scored: tables, equation fragments, code, reference-list entries, and verbatim repeats of an earlier
  paragraph [T:65]. The repeated-paragraph filter was decided on out-of-fold data only (commit 242e96e) [T:973].
* Below 50 words of prose the tool abstains (no verdict; such documents are left out of rates); below about 150
  words scores are unreliable [T:71] [T:94]. An abstention shows as verdict "insufficient text" and a `logit` of
  None in score caches [T:406] [T:806].

### 1.4 Chunking

* Contiguous chunks of at most 256 tokens, exact substrings of the text, ending at paragraph boundaries where
  possible, otherwise at sentence boundaries [T:65].
* Training chunks are cut exactly as at inference (`ProseView` + `chunk_text`) [T:173]. Corpus builders store one
  chunk per document (for essays: a random chunk, `random.Random(h(rid)).randrange(len(chunks))`) [T:434];
  `build_extra_chunks.py` adds every further chunk (all chunks besides the stored one) of Claude-written and red-team documents as extra rows with the
  base row's split, group and metadata (ids end `:x0`, `:x1`, ...; `meta.extra_chunk_of`), skipping a chunk that
  shares more than half of its words with the stored chunk [T:173] [T:88].
* `MAX_TOKENS` and `MIN_WORDS` constants live in `build_corpus.py`; **their values are not recorded** [T:173] [T:434].

### 1.5 Per-chunk model passes ("PairScorer")

* One forward pass each of O and P. Per token t: log p, rank, and for every (sampling A, scoring B) pair the
  expectations mu_AB = sum_v A(v) log B(v) and s2_AB = sum_v A(v) (log B(v))^2; 32 sampled-token log-probs;
  mean-pooled hidden states from **4 layers per model** [T:65].
* Plus one more pass of the observer with the text framed as its own chat reply (assistant context) [T:65].
* Which 4 layers, and how the 32 tokens are sampled: **not recorded** (the README [T:65] gives no more detail).

### 1.6 Feature families

Feature groups in `scripts/train.py`: `ALL_FEATURES = {"zs", "sty", "probe", "mprobe", "lex", "aux"}`, optional extra
`"seq"` (token-sequence CNN, not adopted) [T:469]. A training log showed 238 features (`results/reports/final.log`,
a run with 12,089 / 14,635 training rows, so not the shipped run) [T:708].

* **zs, zero-shot**: log-likelihood, log-rank, entropy, LRR, GLTR buckets, Binoculars (both orientations),
  Fast-DetectGPT analytic (all 4 orientations), per-token curvature quantiles, Lastde and Lastde++, DivEye surprisal
  moments, spectral/autocorrelation of surprisal [T:65].
* **aux, assistant-context gain**: how much more likely the aligned model finds the text as its own reply than as a
  plain document; a proxy for 2026 alignment-imprint / implicit-reward detectors, which need a base model that was
  not reachable [T:65] [T:71].
* **sty, stylometry**: sentence-length burstiness, lexical diversity, punctuation, formatting, function-word profile,
  sloppiness markers, LLM-vocabulary lexicons [T:65].
* **lex, learned lexicon**: data-driven lexicon log-odds, cross-fitted [T:65].
* **probe / mprobe**: see 1.7.
* Typography features and LightGBM `colsample 0.5` were adopted during development (both after looking at held-out
  test results) [T:973]. The lexicon word lists and the full feature list are **not recorded**.

### 1.7 Probes

* Linear probes on the hidden states, cross-fitted, fitted twice: on every AI row ("probe"), and on humans vs current
  chat models only ("modern probes", "mprobe") [T:65] [T:469].
* Modern-probe training sources: `MODERN_SOURCES = ("claude_gen", "frontier", "redteam")` [T:460].
* Reason: about 60% of AI training documents (half of the AI training rows) came from 2019-24 datasets; in the
  ablation the modern probes raised held-out TPR at the 1% threshold from 29% to 46% and Claude TPR at the 5%
  threshold from 39% to 79% (`results/exp/ablate.json`; as stated in the README, from an earlier model) [T:71].
* Probe regulariser and solver: **not recorded**.

### 1.8 Meta-model, training weights, cross-fitting

* LightGBM meta-classifier over all features; out-of-fold (OOF) meta scores from fold models [S] [T:65] [T:469].
* `fit_eval(data, train_ids, test_ids=(), mixed_ids=(), features="all", meta="lgbm", folds=5, sentence_model=True,
  verbose=True, drop=(), cv="family", essay_weight=ESSAY_WEIGHT)` [T:490].
* Training weights: `balanced_weights(ytr, gtr)` (definition **not recorded**), then
  `essay_weighted(..., k=ESSAY_WEIGHT)` which multiplies essay-group rows by k and rescales each class to its
  previous total mass; shipped `ESSAY_WEIGHT = 1.0` (k = 6 tested, not adopted, section 5) [S] [T:490].
  `is_essay_group(g)` = CV family `school_essays` or group starting `claude_gen:r13_` [T:490].
* LightGBM hyperparameters (trees, leaves, learning rate) are **not recorded** apart from colsample 0.5 [T:973].
* Training is deterministic within a process but **not across processes**: repeats must be separate processes
  [S] [T:163] [T:286].

### 1.9 Calibration

* Platt scaling of the meta-model log-odds: `LogisticRegression(C=1e4, max_iter=1000)` on the OOF meta score, with
  sample weights (`det.set_calibration(oof_meta, ytr, ytr == 0, wtr, ...)`); isotonic regression was replaced because
  it gave coarse probability steps on small training sets [T:460] [T:469]. Output is an equal-prior P(AI)
  ("AI-likeness") [T:65].
* Decision thresholds are set separately from human score quantiles, so calibration only affects the displayed
  P(AI) [T:460].

### 1.10 Thresholds and their rule

* `threshold_at_fpr(h, f)`: sort the human scores, `k = ceil((1 - f) * n) - 1`, threshold = `s[k]`; a text is flagged
  with a **strict `>`** (so at most f of the humans are above) [T:460] [T:806].
* `pick_thresholds`: for each target FPR (0.001, 0.01, 0.05), the **highest** threshold over "all training humans"
  and each reference set with at least 100 texts; records which set set it [T:460].
* All scores behind thresholds are OOF scores of training humans; folds are dataset families, so each human score
  comes from a model that never saw that dataset; thresholds are then frozen [T:71].
* References in the shipped model: "student writing" (`label 0 & source == "student_academic"`, pre-ChatGPT student
  coursework, held out as one family) and "school essays" (human rows of `ESSAY_SOURCES`) [T:469].
* Shipped values [T:460] [T:474]:

| tier (FPR) | all training humans (n 7,909) | student writing (n 732) | school essays (n 3,037) | shipped default (set by) |
|---|---|---|---|---|
| very likely (0.1%) | 6.381 | 6.680 | 3.344 | **6.6797** (student writing) |
| likely (1%) | 3.600 | 5.464 | 1.392 | **5.4638** (student writing) |
| possibly (5%) | 1.051 | 4.152 | -0.274 | **4.1516** (student writing) |

* Effect of the rule (shipped model): the pooled 1% threshold would flag 7.0% (51/732) of OOF student writing, the
  student-safe one 0.96% (7/732); pooled 5%: 30.7% (225/732) vs 4.92% (36/732). Held-out human FPR: 0 / 0.067%
  (1/1,486) / 0.34% (5/1,486) at the student-safe thresholds vs 0 / 0.47% (7) / 3.63% (54) at pooled ones [T:474].
  Conflict: the README earlier quoted the previous model's figures (pooled 1% flagged 4.9-5% of student writing;
  0.13% vs 1.28% held-out FPR) and an older code comment said 5.1%; the values above are the verified shipped ones
  [T:406] [T:469] [T:515].
* Student writing stays one CV family: splitting it by author lowered thresholds and raised held-out FPR from 0.1% to
  4.0% at the 1% threshold (`results/exp/ablate2.json`, an earlier model) [T:71] [T:515].
* Previous model (r12) thresholds: 6.8576 / 5.1056 / 3.1319, also all set by student writing; the median OOF score of
  pre-ChatGPT student coursework rose from -1.17 (r12) to -0.18 (shipped) [T:81] [T:88].

### 1.11 Verdict tiers

* Above the 0.1% threshold "very likely AI-generated"; above 1% "likely AI-generated"; above 5% "possibly
  AI-generated / AI-assisted"; below that "inconclusive (within the range of human writing)" while AI-likeness is
  at least 50%, else "likely human-written"; plus a human percentile (share of human calibration texts that score
  lower) [T:65] [T:71] [T:764].
* Per-subset check in training: the share of OOF human scores above each threshold per subset, to catch hard
  populations or mislabelled data (as RaidarLLMDetect News was) [T:469].

### 1.12 Profiles

* Default: the student-safe thresholds above [S] [T:460].
* Opt-in `school_essay` profile for grade 6-12 and English-learner essays: drops the student-writing reference
  (references: all training humans + school essays), so thresholds 6.3805 / 3.6000 / 1.0511, all set by "all
  training humans"; not meant for college, university or IB coursework [S] [T:460] [T:469] [T:65].
* `thresholds_for(profile)`: None, "" or "default" give the default; an unknown profile raises ValueError naming the
  bundle's profiles [S]. API `analyze(text, sentences=True, explain=False, profile=None)` validates the profile
  first; results carry `"profile"` and `"model"` info even for insufficient text [S]. CLI `--profile` (unknown
  profile: argparse error, exit 2) [S] [T:872]; server request field `profile`, ValueError -> HTTP 400, other
  exceptions -> 500 JSON [S]; web page "Writing type" select [S]. `scripts/add_profiles.py` adds profiles to older
  bundles post hoc and checks the default thresholds reproduce [S].
* Web scope note (final wording, recorded in [S]): under the profile, 2 of 70 college-admission essays and 4 of 91
  TOEFL essays (Liang et al.) scored "possibly AI" (none "likely"), against none at the default thresholds [S].

### 1.13 Document scoring

* Long documents: **token-weighted mean of chunk logits**; thresholds and calibration are fitted on single chunks and
  applied to that mean, which narrows the human distribution: conservative for long documents (fewer false
  positives than nominal, lower sensitivity, under-confident P(AI)) [S] [T:71].
* Outputs per document include `prob_ai`, `logit`, `verdict`, `frac_chunks_flagged`, `human_percentile`, per-chunk
  probabilities [T:202] [T:731].

### 1.14 Explanation

* Per-sentence local P(AI) from a window model, for highlighting; optional per-feature contributions (TreeSHAP),
  `--explain` in the CLI, `top_features` in the API result [T:71]. The window model's design is **not recorded**
  (a test `test_sentence_windows_and_features` existed [T:246]).

### 1.15 Interfaces and speed

* CLI: `python -m detector.cli [--explain] [--json] [--profile school_essay] FILE...` (.txt, .md, .pdf, .docx, or `-`
  for stdin); web UI `python -m detector.server --bundle bundle` on 127.0.0.1:8000, or
  `AIDETECTOR_BUNDLE=bundle uvicorn detector.server:app`; Python `AIDetector("bundle").analyze(...)` [T:71].
* Speed: about 3 s per 256-token chunk on 4 CPU cores (about 5-6 s per 400 words) [T:71]; extraction ran at 3.31
  s/text for 1,664 rows [T:599]; assistant-context extraction 0.88 s/doc [T:655].

---

## 2. Data

### 2.1 Training corpora and splits of the shipped model

* `final_train.CORPORA` (15 JSONL files in `data/processed/`): corpus_v3, corpus_phase3, corpus_r9, corpus_sa2,
  corpus_redteam, corpus_extra, corpus_extra_r2, corpus_aug, corpus_humanizer, corpus_humanizer2, corpus_r11,
  corpus_extra_r11, corpus_essays, corpus_r13, corpus_extra_r13 [T:429].
* Row fields: id, text, label (0 human, 1 AI, -1 mixed), split (train / test / mixed), source, subset, group,
  generator, domain, variant, meta [T:135] [T:950]. Mixed rows (label -1, split "mixed") are evaluation only
  [T:52] [T:71].
* Shipped report: 19,373 training rows (7,909 human, 11,464 AI), 8,141 test rows, of which 4,889 held out
  (1,486 human / 3,403 AI) [T:65] [T:474] [T:935] [T:981].
* The shipped training log (`results/final_run2_train.log`) reported `corpus rows without features (left out):
  {'test/0': 1096, 'train/1': 2198, 'test/1': 1047}`; the same line appears in the essay-weight and few-shot
  experiment logs [T:699] [T:704] [T:708]. Why those rows had no features is **not recorded**.
* Raw dataset directories present in `data/raw/` on 2026-10-28 (for the data-source list see DATA_SOURCES.md):
  2026-AI-DETECTOR-BENCHMARK, AI-Detection-Student-Writing, ASAP-AES, AdaDetectGPT, ArGPT, ArguGPT,
  Assessing-LLM-Text-Detection-in-Educational-Contexts (GEDE), BiScope, Binoculars, CHEAT, ChatGPT-Detector-Bias,
  CheckGPT, DALD, DNA-GPT, DetectRL, ELLIPSE-Corpus, ELLIPSE-extra, EditLens-nonnative, ImBD,
  LLM-AI-Generated-Text-Detection (DAIGT v2), LLM-DetectAIve, Lastde_Detector, M4, MixSet, OUTFOX, RaidarLLMDetect,
  ReMoDetect, SeqXGPT, TOCSIN, Text-Fluoroscopy, ai-polished-text, chatgpt-comparison-detection-HC3-Plus,
  chatgpt-student-essay-study, claude_gen, claude_gen_inputs, fast-detect-gpt, fewshot_gen, flagged, frontier,
  ghostbuster-data, glimpse, human_detectors, ib, ib2, jfleg, local_gen, student_academic, student_academic2,
  stylometric-ai-detection, truth-mirror (HART) [T:347]. The README called it "36 public datasets (GitHub-hosted)"
  catalogued in `docs/datasets_catalog.md` [T:71].

### 2.2 Composition

* **Claude-written text (`data/raw/claude_gen/`)**: documents written for the project by Claude Opus/Sonnet/Haiku 5.5
  and Fable 5.1 (rounds r1-r14) in IB-coursework, university, web and general genres; default, student-voice,
  "humanized", casual and "notes to prose" styles; plus paraphrase attacks and AI-polished human text. Whole batches
  are held out [T:71] [T:950]. Project Claude 5.x rows: 4,278 of 11,464 AI training rows (37.3%: opus 1,363 + 15
  paraphrase, sonnet 1,204, haiku 936, fable 760) and 1,462 of 3,403 held-out AI rows (43.0%) [T:973] [T:981].
  Conflict: the first audit pass said 4,282 (37.4%); 4,278 is the verified value [T:981].
* README description (written for the October 22 model): 1,137 documents by Claude 5.x (39 complete IB documents kept
  for evaluation only), 24 human texts polished by Claude (AI-assisted class, evaluation only), 177 red-team evasion
  texts, 3,230 texts from 2025-26 frontier models and humanizer tools [T:71].
* **Frontier text (`data/processed/frontier_extra.jsonl`)**: 2025-26 frontier-model text from public benchmarks;
  whole sources held out, except HumanizerBench, split by humanizer tool on disjoint source texts: raw outputs and 12
  tools in training, the 5 remaining tools' outputs held out [T:71]. The file holds 439 generators and 26,306 AI
  rows; for the flagship models with no test text it holds 57-528 unscored fiction rows each (EQ-Bench,
  lechmazur) [T:981]. Model A sees no frontier data [T:71].
* Frontier sources by role in the shipped model (label 0/1 counts) [T:935]: training: AI-Humanizer-dataset (0/547),
  DNA-DetectLLM (158/299), EQ-Bench-creative (0/152), KarrAbstracts (159/308), lechmazur-writing (0/248),
  slop-forensics (0/163), HumanizerBench (0/512 train, 200 in-distribution test); held out: EditLens (75/225), MIRAGE
  (120/221), SlopBench (135/296), yt-script-benchmark (17/20), HumanizerBench (0/49). Other held-out sources:
  2026-AI-DETECTOR-BENCHMARK (500/500), ChatGPT-Detector-Bias (300/300), human_detectors (149/150).
* **Pre-ChatGPT student writing** (`student_academic*.jsonl`): git-dated repositories (school reports, NEA write-ups,
  lab reports, ESL writing), the human class's hardest negatives; 732 OOF human rows [T:71] [T:474].
* **Red-team** (`results/redteam/`): evasion texts by Claude agents under 10 strategies (persona, noise, style
  mimicry, self-paraphrase, ...); some strategies held out; 54 held-out texts [T:65] [T:71].
* **IB documents** (`ib_ias.jsonl` 107, `ib_ias2.jsonl` 43): public IB IAs, EEs and TOK essays from GitHub, with
  git-date evidence for the pre-ChatGPT ones; evaluation only; 118 pre-ChatGPT, 32 post-2022 (authorship unknown,
  reported, not ground truth) [T:65] [T:71].
* **School essays (`corpus_essays.jsonl`, 6,031 rows; `scripts/build_essays.py`)** [T:81] [T:88] [T:183]:
  3,293 human = PERSUADE 2.0 via DAIGT 1,275 + via OUTFOX 518 (315 train, 199 test, 4 valid) + ELLIPSE 1,500
  (1,100 train, 400 test); 2,738 AI = DAIGT 627, OUTFOX 1,121 (incl. DIPPER/OUTFOX attacks), GEDE 990 (592 BAWE,
  364 argument-annotated essays, 34 PERSUADE; 417 DIPPER paraphrases, 306 gpt-4o-mini, 267 Llama-3.3). GEDE adds
  no human rows; its 72 PERSUADE human rows were already in corpus_v3. About 16% of the "school-essay rows" are not
  school essays (BAWE/argument essays). Placeholders such as Generic_Name filled consistently [T:71].
* **Claude rounds 13/14 (`corpus_r13.jsonl`, `corpus_extra_r13.jsonl`)**: 480 documents, 120 per model: 456
  Claude-written AI essays (incl. 72 college course papers and 48 essays for the ASAP prompts) + 24 human essays
  polished by Claude (label -1, mixed); prompts cover grades 6-12, English-learner/ESL, IB/high-school and college;
  corpus_extra_r13 has 702 rows; ids like `claude_gen:r13_fable_college:000` [T:88]. Built with
  `build_gen_corpus.py --exclude <existing corpora> --out corpus_r13.jsonl` then
  `build_extra_chunks.py --corpora corpus_r13.jsonl --out corpus_extra_r13.jsonl` [T:88] [T:173].
* **AI training rows per family** (verified audit table; unmodified rows, + humanized/paraphrased) [T:981]:
  Claude 5,041 (+121) 45.0%; OpenAI 2,513 (+227) 23.9%; Google Gemini/PaLM 641 (+293) 8.1%; Meta Llama 683 6.0%;
  Mistral 148 1.3%; DeepSeek 92 (+39) 1.1%; xAI Grok 83 (+37) 1.0%; Qwen 93 0.8%; GLM 58 0.5%; Kimi 19 0.2%.
  Largest single generators in training: gpt-3.5-turbo 918, claude-opus-5.5 702, claude-sonnet-5.5 687,
  claude-fable-5.1 541, claude-haiku-5.5 527 (by raw generator string; batch-named rows such as `r2_opus_ee` are
  counted separately, so these are lower than the per-model totals above) [T:941].

### 2.3 Split rules

* Test batches of generated text: `build_corpus.TEST_BATCHES` / `gen_split` decide which batches are held out
  (contents **not recorded**) [T:88] [T:950].
* Test batches generated from training-split seeds are never counted as held out:
  `SEEDED_FROM_TRAIN = {"r2_opus_paraphrase"}` [T:469]. Red-team texts that imitated a TEST-split human document are
  never used for training [T:125].
* `corpus_essays.jsonl` rules [T:88] [T:429] [T:434]: DAIGT rows split by a hash of the text (`h(raw200) % 4`),
  ELLIPSE by build_corpus's hash rule; grouped units are OUTFOX essay ids and GEDE question ids only (no prompt-level
  separation: all 15 DAIGT and 44 ELLIPSE prompts occur in both splits; 1,411 essay groups never straddle splits;
  asserted in code). Existing essay rows of other corpora are indexed by 8-word shingles; 'mixed' rows count as test.
  Post-selection filters: (a) OUTFOX essays used by the splice evaluation set are moved to test; (b) no new GEDE test
  row from a question that already has training rows; (c) no new row sharing text (Index hit) with any row of the
  corpora listed before corpus_essays in CORPORA; GEDE comparison-set question groups (`dataset/mixed_dataset_ids.txt`)
  are moved to test unless an existing corpus already trains on them. Output shuffled with `random.Random(1234)`,
  written atomically. `ESSAYS_OUT` env var redirects the output; `--dry-run` exists.
* Reproducibility of corpus_essays: filter (c) originally read all of CORPORA, so after corpus_r13 was added
  (commit 9f66676, 2026-10-27 09:09) a rebuild gave 6,020 rows, and a fresh rebuild failed with FileNotFoundError;
  fixed to read only the corpora listed before corpus_essays, after which a rebuild was byte-identical (6,031 rows)
  [T:406] [T:450] [T:549].

### 2.4 Cross-validation families

* Folds are whole datasets / dataset families (`cv="family"`, `scripts/train.py` `CV_FAMILY` regexes, `cv_family`,
  `cv_unit`); groups of one family (same authors / benchmark) share a fold, and a test group whose family has training
  rows is not held out [T:71] [T:469] [T:490]. Some public human sources (XSum, arXiv, Yelp) recur across datasets
  [T:71].
* `school_essays` family = `ESSAY_SOURCES` (ELLIPSE-Corpus, LLM-AI-Generated-Text-Detection, OUTFOX,
  Assessing-LLM-Text-Detection-in-Educational-Contexts) + the round-13 PERSUADE/ELLIPSE Claude batches +
  `fewshot_gen:` groups; one family because DAIGT and OUTFOX both hold PERSUADE essays, ELLIPSE overlaps PERSUADE and
  GEDE has PERSUADE essays too (separate units would make the essay thresholds too lenient) [S] [T:469].
* Student writing (`student_academic`) is one family (see 1.10) [T:71]. HumanizerBench is not merged: its
  unseen-tool test group stays held out [T:469].

### 2.5 Held-out definition

* `heldout_mask`: a test row is held out when no training row shares its `heldout_family` (computed from
  `group`, else `source`) and its subset is not in `SEEDED_FROM_TRAIN`; other test rows are in-distribution splits of
  training datasets [T:52]. `heldout_family` keeps `claude_gen` groups (batches) separate [S].
* Held-out numbers are the headline; in-distribution test rows are reported separately [T:71].

### 2.6 Evaluation-only document sets and frozen id lists (`scripts/eval_docs.py --set <name>`, one set per run)

| set | definition | source |
|---|---|---|
| asap | ASAP-AES sets 1, 2, 7, 8 (US grades 7, 8, 10), 250 per set in crc32(essay_id) order, Liang et al.'s 88 Hewlett essays excluded; entity tags (@PERSON1) filled; + 48 round-14 Claude essays (`r14_*_asap`); 1,048 docs, 13 humans too short (987 scored) | [T:47] [T:93] [T:94] |
| persuade | 1,000 PERSUADE 2.0 human essays (DAIGT copy, `source == persuade_corpus`), crc32(text[:300]) order, >= 150 words, rejected if >= 3 shared 8-word shingles with a row of the indexed essay datasets (DAIGT, OUTFOX, ELLIPSE, GEDE, chatgpt-student-essay-study); frozen in `data/processed/eval_persuade_ids.json` | [T:47] [T:145] [T:830] |
| ellipse | 600 ELLIPSE essays (train file + test), same rule; frozen in `eval_ellipse_ids.json`; a frozen essay that later shares text aborts the run | [T:47] |
| kaggle | released test essays of the Kaggle "LLM - Detect AI Generated Text" competition (AI-Detection-Student-Writing, commit c56894d, 2024-04-17): all 2,209 AI + 1,500 of 5,733 human (crc32 order), PERSUADE prompts 2-6; excluded if any corpus row has >= 50% of its 8-word shingles in the essay; frozen in `eval_kaggle_ids.json` (check reads every corpus, about 5 minutes) | [S] [T:93] [T:737] |
| slop | 811 SlopBench essay items, ids `slop:<id>`; label human 0, ai/humanized/paraphrased 1, polished/continued -1; results keyed by sha256 of the scored text (0 mismatches) | [S] [T:93] |
| fewshot | 185 accepted few-shot imitations (section 5), whole, all AI; human side = the frozen PERSUADE set | [T:740] [T:833] |
| bias | Liang et al. 2023 (ChatGPT-Detector-Bias), 925 docs | [T:946] |
| humdet | Russell et al. 2025 (human_detectors), 300 articles | [T:946] |
| bench2026 | 2026 AI Detector Benchmark, 1,000 texts (500 human Pile, 500 AI from 13 models) | [T:99] [T:946] |
| gedecmp | GEDE comparison file, 529 docs (the comparison reports a filtered subset, 4.8) | [T:946] [T:967] |
| ib, textbook, fullia | public IB documents; OpenStax textbook sections before 2022-11 (79); 39 complete AI-written IB documents by Claude 5.x | [T:65] [T:946] |
| splice | `splice_eval.jsonl`, sentence-level AI spans | [T:47] |

* Score caches: `results/docs_eval/<set>__<bundle tag>.json` with the bundle fingerprint; a changed bundle forces
  re-scoring of every document; `bench_compare.py` refuses a cache made by another bundle [T:731] [T:806].
* Shingles: lower-cased `\w+` tokens, 8-word windows, crc32 (`build_essays.shingles`); `Index` "hits" at >= 5 shared
  shingles by default; the persuade/ellipse selection used `min_shared=3` [T:47] [T:57].

### 2.7 Exclusions

* `data/processed/audit.json` (from `scripts/audit_overlap.py`): rows removed or flagged (verbatim-human "AI" rows,
  chunking artefacts, document-level train/test overlap); keys include `exclude`, `exclude_reasons`, `drop_train`,
  `mixed_seen`; the final run asserted that only `SeqXGPT:d3997a0d:27087:c:h` among `:h` rows and no
  `human_detectors` row is excluded, and at most 30 unresolved chunk artefacts [T:71] [T:420] [T:425].
* `data/processed/manual_exclusions.json`: 88 rows "excluded everywhere after manual verification (error analyses
  of the interim models)", from commits 4084824 (2026-10-21, 22 exclusions), eed0917 (RaidarLLMDetect News, labels
  mixed upstream) and ea9064d (pre-final review) [T:985] [T:988]. Categories (row counts) [T:988]: 4 SlopBench
  "classics" items whose AI base text derives from public-domain human text; 3 yt-script-benchmark human scripts
  (S016-S018) describing 2025 events although dated 2023; 15 SlopBench human college essays that duplicate
  ChatGPT-Detector-Bias essays (both held out); 65 RaidarLLMDetect News rows (16 from the GPT file, which holds
  genuine wire copy; 22 from the human file, which mixes in GPT-3.5 text, 19 of 22 featurised rows reading as GPT;
  27 rewrites of those inputs); 1 SeqXGPT chunk artefact (`SeqXGPT:d3997a0d:27087:c`, failed the contiguity check).
* Few-shot generations rejected for copying their example essays (10) are not committed [T:905].
* GEDE comparison: 359 answers to questions any training row comes from (this removes every PERSUADE question) and
  19 argument-annotated human essays without text are left out [T:99] [T:188].

### 2.8 Overlap of the evaluation sets with corpus rows (scan of 2026-10-28)

Eval essays sharing >= 3 8-word shingles with any corpus row (scan `scan2.py`, every corpus row) [T:110] [T:115]
(Conflict: the summary, from an earlier scan, said ASAP had 75 with test rows (Liang/SlopBench Hewlett copies) and 2
with training rows [S]; the later full scan printed in the transcript gives the counts below):

| set | any row | training row (max shared) | test row (max) | mixed row (max) |
|---|---|---|---|---|
| PERSUADE | 21 | 10 (11) | 13 (146) | 1 (3) |
| ASAP | 27 | 2 (3) | 25 (8) | 0 |
| ELLIPSE | 6 | 0 | 0 | 6 (88) |

* Training-row overlaps are quotations of the assignment's source text or stock phrases ("the human driver must
  remain alert ..."); one PERSUADE essay (3c1cecf5) is also a HART human test row (146 shared); one shares 21 with an
  AI-labelled HART test row; five ELLIPSE essays are the originals of Claude-polished mixed rows (14-88 shared)
  [T:110] [T:135] [T:139]. The claim "share no text with any row of our corpora" was corrected to "none of them used
  for training" with these exceptions described; results were unchanged [T:145] [T:157]. Confirmed by the
  2026-11-07 audit (section 6) [T:967].

### 2.9 Sources tried and not used

* W&I+LOCNESS (cl.cam.ac.uk) and ilexir: HTTP 403 from the proxy [T:342].
* PELIC learner corpus (GitHub, commit c4526baeb8fb, CC BY-NC-ND 4.0): its data files are Git LFS objects that the
  session's anonymous git lane did not serve; media.githubusercontent.com and Zenodo returned 403; dropped [T:352]
  [T:358] [T:362] [T:364] [T:368] [T:374] [T:380] [T:385].

---

## 3. Final results of the shipped model (fingerprint c32bc1473da2a6ec)

### 3.1 Held-out test rows, chunk level (1,486 human / 3,403 AI chunks)

| measure | shipped | previous (r12, same rows) | source |
|---|---|---|---|
| AUROC | 0.9949 | 0.9936 | [S] [T:88] |
| very likely: TPR / FPR at own threshold | 37.5% / 0% | 41.1% / 0% | [T:228] |
| likely: TPR / FPR | 69.6% / 0.07% (1 human) | 75.9% / 0.13% | [S] [T:228] [T:233] [T:474] |
| possibly: TPR / FPR | 84.9% / 0.34% (5 humans) | 91.7% / 1.28% | [S] [T:228] [T:233] [T:474] |
| TPR at an oracle 1% FPR (`tpr@1%fpr(oracle)`) | 0.9248 | – | [T:88] |

Matched FPR, repo convention (`threshold_at_fpr`, strict `>`), previous -> shipped, TPR % [S] [T:88]:

| FPR | 0.1% | 0.25% | 0.5% | 1% | 2% | 5% |
|---|---|---|---|---|---|---|
| previous | 71.8 | 84.5 | 88.9 | 90.5 | 93.7 | 96.8 |
| shipped | 75.4 | 82.6 | 89.0 | 92.5 | 95.7 | 97.4 |

* At 0.25% exactly 3 of 1,486 humans may be above; 0.25% itself cannot be reached (steps 0.20% / 0.27%) [T:81]. The 0.5%
  gain is 3,026 -> 3,028 of 3,403. Conflict: an interpolated `np.quantile` gave 85.7 -> 83.1 at 0.25% (4 humans
  through, 0.27% FPR); superseded [T:81] [T:88].
* Chunk-level by split: held-out AUROC 0.9949 / 69.6% likely; in-distribution test 0.9914 / 34.5%; OOF 0.9442 /
  49.4% (composition effect: OOF and in-distribution sets hold hard old or attacked sets) [T:973].
* Removing the project's own Claude text (43% of held-out AI rows) leaves AUROC 0.9936 and 69.4% likely [T:973].
* Run-to-run noise: five retrains of the shipped configuration spanned 66.2-72.2% likely on held-out (sd 2.32)
  [T:973]. 95% upper bounds of the 0.07% and 0% FPR claims are roughly 0.2-2% [T:973].

### 3.2 Whole documents (default thresholds unless noted)

| set | result | source |
|---|---|---|
| pre-ChatGPT public IB IAs/EEs/TOK (118) | all "likely human", none flagged, max P(AI) 0.23 | [S] [T:65] |
| post-2022 IB documents (32, authorship unknown) | 30 likely human, 1 inconclusive, 1 possibly AI | [S] [T:65] |
| OpenStax textbook sections before 2022-11 (79) | none flagged | [S] [T:65] |
| complete AI-written IB documents (39, Claude 5.x) | 11 likely (28.2%: sonnet 1/14, haiku 10/13, opus 0/6, fable 0/6), 33 possibly or more (84.6%) | [T:65] [T:973] [T:981] |
| texts Claude wrote for the test (34, three sets) | 26 likely or very likely, 7 possibly, 1 inconclusive | [S] [T:65] |
| famous public-domain human texts (6) | all likely human | [S] [T:65] |
| held-out red-team evasion texts (54) | 24 likely or more, 44 possibly or more | [S] [T:65] |
| single published zero-shot detectors with the same LMs | held-out AUROC 0.56-0.67 | [S] [T:65] |
| human school essays: ASAP 987 scored, PERSUADE 1,000, ELLIPSE 600, Kaggle 1,500 | 0 flagged, at default and at the school-essay profile | [S] [T:93] [T:94] |
| ASAP Claude essays (48, project round 14) | 68.8% likely / 93.8% possibly; profile 95.8% / 100%; AUROC 1.000 | [T:94] |
| Kaggle test essays (1,500 human / 2,209 AI) | 8.9% likely / 24.4% possibly; profile 27.7% / 36.4%; AUROC 0.919 | [T:93] |
| SlopBench (249 human vs 249 AI by six 2026 models) | AUROC 1.000; 97.2% likely (242/249), 99.2% possibly; no human flagged at default; profile flags 8/249 humans at possibly (5/91 TOEFL, 3/70 college; none at likely; highest human logit 2.137) | [T:233] [T:399] [T:406] |
| few-shot imitations (185) vs PERSUADE humans (1,000) | AUROC 0.998; 5.9% likely / 13.5% possibly; profile 20.0% / 65.9%; verdicts: 47 likely human, 113 inconclusive, 14 possibly, 11 likely | [T:764] [T:769] [T:840] |
| 2026 AI Detector Benchmark (992 of 1,000 scored) | 89.4% likely at 0/492 human FPR; possibly 95.6% at 1/492 (0.2%); AUROC 0.9996 | [T:214] |

### 3.3 Previous model (r12, October 22) for contrast

* Same documents, likely / possibly-or-more, previous -> shipped [T:65] [T:233]: complete AI-written IB documents
  (39) 22/39 -> 11/33; held-out red-team (54) 39/50 -> 24/44; ChatGPT college essays after a "literary language"
  self-edit (31) 38.7%/83.9% -> 29.0%/58.1%; ChatGPT CS224N abstracts (145) 42.1%/85.5% -> 28.3%/69.7%; human
  documents (Liang 394, pre-ChatGPT IB 118, textbook 79) 0/1 (a CS224N abstract) -> 0/0.
* README of the previous model (its own held-out set of 1,486 human / 3,046 AI): AUROC 0.993, 75.7% likely at
  0.13% FPR, 91.2% possibly at 1.3%; IB max P(AI) 0.31; famous texts 5 likely human + 1 inconclusive (memorised
  opening of *Pride and Prejudice*); own texts 30 likely / 4 possibly; one post-2022 IB document "likely AI" [T:233].
  (On the shipped model's 3,403-AI held-out set the previous model scores 75.9% / 91.7%, 3.1.)
* Why the shipped model flags less at its thresholds: its 'likely' and 'possibly' thresholds rose (5.11 -> 5.46,
  3.13 -> 4.15; 'very likely' fell 6.86 -> 6.68) because polished pre-ChatGPT coursework scored higher out of fold
  [T:88] [T:233].

---

## 4. Same-item comparisons with other detectors

Rules [T:94] [T:775] [T:806]: every comparison scores the same documents the other detectors were run on, whole,
through the production API. Others' published outputs are as old as their runs. Desklib AI Text Detector v1.01
(DeBERTa-v3-large, mean pooling, one linear unit, sigmoid on the first 768 tokens, threshold 0.5; RAID leaderboard
94.87% at 5% FPR non-adversarial) and OpenAI's 2019 RoBERTa-base GPT-2 output detector (softmax index 0, first 510
tokens, threshold 0.5) were run locally; their caches `results/bench/baseline_<det>__<set>.json` carry a sha of the
scored text and a `complete` flag, and incomplete caches are labelled partial. Other classifiers: AI if score > 0.5.
Source of all tables below: `docs/COMPARISON.md` (tag final2) as printed in [T:93] [T:94] [T:99] [T:840].

### 4.1 Liang et al. 2023 (share flagged; human rows = false positives) [T:94]

| set (n) | ours likely | ours possibly | profile possibly | GPTZero | Originality | ZeroGPT | Sapling | Crossplag | Quill | HF RoBERTa 2023 | Desklib (here) | RoBERTa (here) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TOEFL, non-native (91) | 0.0 | 0.0 | 4.4 | 51.6 | 75.8 | 48.4 | 68.1 | 51.6 | 74.7 | 58.2 | 53.8 | 58.2 |
| US 8th grade (88) | 0.0 | 0.0 | 0.0 | 0.0 | 1.1 | 0.0 | 4.5 | 12.5 | 9.1 | 9.1 | 6.8 | 9.1 |
| college admission (70) | 0.0 | 0.0 | 2.9 | 1.4 | 4.3 | 2.9 | 1.4 | 0.0 | 1.4 | 0.0 | 21.4 | 0.0 |
| CS224N abstracts (145) | 0.0 | 0.0 | 0.7 | 0.7 | 7.6 | 0.0 | – | 3.4 | – | 1.4 | 51.0 | 1.4 |
| ChatGPT college essays (31, AI) | 96.8 | 100 | 100 | 100 | 41.9 | 100 | 74.2 | 58.1 | 58.1 | 58.1 | 100 | 58.1 |
| same, "literary" self-edit (31, AI) | 29.0 | 58.1 | 100 | 12.9 | 0.0 | 9.7 | 0.0 | 0.0 | 0.0 | 0.0 | 100 | 0.0 |
| ChatGPT abstracts (145, AI) | 28.3 | 69.7 | 98.6 | 13.8 | 58.6 | 31.0 | 67.6 | 36.6 | 57.2 | 41.4 | 100 | 41.4 |
| same, "technical language" self-edit (145, AI) | 8.3 | 25.5 | 74.5 | 0.7 | 27.6 | 1.4 | 17.9 | 9.0 | 24.1 | 9.7 | 95.2 | 9.7 |
| TOEFL with GPT-4-enhanced word choice (91, GPT-edited human) | 6.6 | 24.2 | 79.1 | 18.7 | 12.1 | 16.5 | 13.2 | 3.3 | 14.3 | 4.4 | 100 | 4.4 |
| 8th-grade essays simplified by GPT-4 (88, 87 scored by us; GPT-edited human) | 2.3 | 10.3 | 54.0 | 38.6 | 98.9 | 38.6 | 55.7 | 51.1 | 59.1 | 54.5 | 100 | 54.5 |

GPT-edited human rows are shown as measured; whether flagging them is right depends on policy [T:94]. Profile 'likely'
on the AI rows: college 100, literary self-edit 67.7, abstracts 80.0, technical self-edit 32.4 [T:94].

* Rule "> 0.5" reproduces the paper's 61.22% mean TOEFL FPR [T:94]. Pangram v3.2 (EditLens release, 2026) scores
  0.0% of the same 91 TOEFL essays above 0.5 (highest 0.35; texts verified identical) [T:94].
* AUROC pairs, ours vs best other: college human vs ChatGPT 1.000 (GPTZero 0.986, ZeroGPT 1.000, Desklib 1.000);
  vs self-edited 0.999 (Desklib 0.995, GPTZero 0.871); abstracts 0.998 (Desklib 0.986); self-edited abstracts 0.985
  (Desklib 0.892); TOEFL original vs GPT-4-polished copy 0.969 (Desklib 0.970, others <= 0.282) [T:94] [T:406].

### 4.2 ASAP and the project's Claude essays [T:94]

AI likely / possibly / profile possibly / Desklib / RoBERTa: fable 58.3/91.7/100/41.7/8.3; haiku 66.7/91.7/100/58.3/25.0;
opus 66.7/91.7/100/66.7/16.7; sonnet 83.3/100/100/75.0/25.0; all 68.8/93.8/100/60.4/18.8. Human (1,000; 987 scored by
us): ours 0 at every tier and profile; Desklib 4.3%, RoBERTa 3.9%. AUROC ours 1.000, Desklib 0.885, RoBERTa 0.685;
per Claude model against all ASAP humans, ours 1.000 for each, Desklib 0.813 (fable) / 0.919 (haiku) / 0.886 (opus) /
0.920 (sonnet), RoBERTa 0.598 / 0.727 / 0.724 / 0.690 [T:94] [T:406]. Caveat: the AI side is the project's own
Claude 5.x pipeline [T:973].

### 4.3 PERSUADE and ELLIPSE human essays [T:93]

PERSUADE (1,000): ours 0% at every tier and profile; Desklib 3.1%, RoBERTa 3.7%. ELLIPSE (600): ours 0%; Desklib
4.2%, RoBERTa 3.8%. Vendor claims cited in the notes (not reproducible here): Pangram 0 false positives on 25,996
PERSUADE and 3,907 ELLIPSE essays [T:93].

### 4.4 Kaggle competition test essays [T:93]

| AI group (n) | ours likely | ours possibly | profile possibly | Desklib >0.5 | RoBERTa >0.5 | AUROC ours / Desklib / RoBERTa | within-prompt AUROC ours / Desklib |
|---|---|---|---|---|---|---|---|
| Bard GLM (104) | 31.7 | 80.8 | 92.3 | 95.2 | 92.3 | 0.967 / 0.987 / 0.966 | 0.966 / 0.985 |
| Gemini 27B (157) | 0.0 | 0.6 | 1.3 | 100 | 39.5 | 0.944 / 0.997 / 0.800 | 0.925 / 0.997 |
| Gemini 68B (368) | 0.0 | 0.0 | 0.8 | 99.2 | 35.1 | 0.935 / 0.993 / 0.814 | 0.916 / 0.994 |
| Gemini LLMIT 27B (49) | 14.3 | 77.6 | 100 | 100 | 100 | 1.000 / 1.000 / 0.997 | 1.000 / 1.000 |
| Gemini LLMIT 68B (67) | 7.5 | 62.7 | 91.0 | 97.0 | 89.6 | 0.978 / 0.988 / 0.962 | 0.969 / 0.987 |
| LLMIT ULM 1B (140) | 0.7 | 2.9 | 42.1 | 100 | 65.0 | 0.991 / 1.000 / 0.918 | 0.994 / 1.000 |
| LLMIT ULM 24B (177) | 28.2 | 78.0 | 97.2 | 100 | 97.2 | 1.000 / 1.000 / 0.993 | 1.000 / 1.000 |
| LLMIT ULM 340B (399) | 16.3 | 42.1 | 62.4 | 99.0 | 54.4 | 0.984 / 0.996 / 0.799 | 0.986 / 0.996 |
| ULM 24B (336) | 0.0 | 0.0 | 2.4 | 78.3 | 23.5 | 0.826 / 0.901 / 0.671 | 0.846 / 0.902 |
| ULM 340B (308) | 0.0 | 0.0 | 1.3 | 86.0 | 10.1 | 0.756 / 0.941 / 0.622 | 0.774 / 0.940 |
| chat-gpt (GPT-4) (104) | 34.6 | 62.5 | 96.2 | 99.0 | 24.0 | 0.999 / 0.999 / 0.679 | 1.000 / 1.000 |
| all AI (2,209) | 8.9 | 24.4 | 36.4 | 94.1 | 45.8 | 0.919 / 0.974 / 0.792 | – |
| human (1,500) | 0.0 | 0.0 | 0.0 | 8.5 | 3.6 | | |

* Labels as released: ULM = PaLM 2 family, LLMIT = instruction-tuned, chat-gpt = GPT-4; the competition leaderboard
  used a mostly unreleased hidden test set, so its scores are not comparable; Desklib's model card names RAID as its
  dataset and gives no further training data [T:93]. Within-prompt AUROC: each prompt's AI essays against that
  prompt's humans, weighted by AI essays, prompts with fewer than 10 humans left out [T:806].
* Conflict: earlier Desklib Kaggle numbers 10.5% / 93.1% / 0.965 came from a partial run (702 of 1,500 humans, 1,048
  of 2,209 AI); the complete run gives 8.5% (127/1,500), 94.1% (2,078/2,209), 0.974 (0.9737) [T:88].

### 4.5 Few-shot imitations by small local models (185 AI vs 1,000 PERSUADE humans) [T:840]

| texts (n) | ours likely | ours possibly | profile likely | profile possibly | Desklib | AUROC ours / Desklib |
|---|---|---|---|---|---|---|
| granite4.1-3b (46) | 4.3 | 6.5 | 6.5 | 45.7 | 100 | 0.997 / 1.000 |
| llama3.2-3b (49) | 16.3 | 40.8 | 53.1 | 91.8 | 100 | 1.000 / 1.000 |
| qwen3.5-4b (41) | 2.4 | 4.9 | 12.2 | 68.3 | 100 | 0.998 / 1.000 |
| smollm3-3b (49) | 0.0 | 0.0 | 6.1 | 57.1 | 100 | 0.998 / 1.000 |
| all AI (185) | 5.9 | 13.5 | 20.0 | 65.9 | 100 | 0.998 / 1.000 |
| human PERSUADE (1,000) | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | |

Against the 1,500 Kaggle humans: ours AUROC 0.997, Desklib 0.999 [T:769] [T:796].

### 4.6 SlopBench (SlopTotal, scored 2026-10-01) [T:93]

* Set: SlopBench's copies of Liang et al.'s TOEFL (91), US 8th-grade (88) and college (70) essays, each paired with an
  essay written on 2026-10-01 by one of DeepSeek-v4.1-flash, GPT-6 Luna, Qwen3.8-flash, GLM-5.3-flash,
  Llama-4-Maverick, Mistral-Small-2603, plus essay hard cases; SlopTotal's ensemble and 23 engines published per item;
  SlopTotal shown "calibrated" (leave-one-source-out held-out scores, since 2026-10-05) and "pre-calibration";
  its Binoculars / Fast-DetectGPT are GPT-2 re-implementations [T:93] [S].
* AUROC, all essays human vs AI counterparts (249/249): ours 1.000; SlopTotal calibrated 0.989; TMR 0.985; SlopTotal's
  Desklib DeBERTa engine 0.981; Fakespot 0.971; SuperAnnotate 0.957; ReMoDetect 0.954; Binoculars 0.947; SlopTotal
  pre-calibration 0.936. Human vs humanized/paraphrased AI (249/112): ours 1.000, SlopTotal calibrated 0.969 [T:93].
* Human false positives (TOEFL / 8th grade / college): ours 0/0/0 at likely and possibly; profile possibly 5.5/0/4.3;
  SlopTotal calibrated "called AI" (>= 55) 15.4/0/4.3, "flagged" (> 45) 26.4/0/11.4; TMR 85.7/36.4/35.7; Desklib
  DeBERTa engine 52.7/10.2/22.9 [T:93].
* Ours on other rows (likely / possibly / profile possibly): AI counterparts 95.6-100 / 98.9-100 / 100; humanized or
  paraphrased (112) 96.4 / 97.3 / 100; human essay polished by a 2026 model (56) 5.4 / 17.9 / 37.5; human opening
  continued by a 2026 model (54) 22.2 / 37.0 / 68.5; TOEFL with GPT-4-enhanced word choice (91) 6.6 / 24.2 / 79.1
  [T:93].
* Per generator, AUROC vs the 249 humans: ours 1.000 for all six; SlopTotal calibrated 0.970 (glm-5.3-flash) to 0.999
  (llama-4-maverick) [T:981].
* Note: SlopBench's human side is Liang's essays, so it is not independent of 4.1 [T:973]. Conflict on the overlap
  count: the reuse audit reported 231 of 249; the generalisation verifier says SlopBench and Liang humans share all
  249 essays, and COMPARISON.md calls them the same texts, whitespace aside [T:93] [T:973].

### 4.7 ELLIPSE essays scored by nine open detectors (Sukhanov 2026, "Fixed by AI, Flagged as AI") [T:99] [T:130]

305 essays of our ELLIPSE set that come from ELLIPSE's train file (joined by `text_id_kaggle`); cuts at the
classifier default 0.5 and at 1% / 5% FPR on 3,000 native PERSUADE essays; the paper read the first 512 tokens of
the raw text, we score the whole essay with placeholders filled. Share flagged (default / 1% cut / 5% cut): ours
– / 0.0 / 0.0 (profile the same); openai_2019 3.3/0.0/3.3; hc3_2023 8.9/1.3/3.3; radar_2023 28.5/1.3/4.9;
superannotate_2024 21.3/0.0/0.7; fakespot_2025 1.6/0.3/0.7; desklib_2025 3.9/1.3/4.6; logppl –/0.7/2.6; binoculars
–/0.0/2.3; fastdetect_qwen –/0.7/2.6 [T:99] [T:130].

### 4.8 GEDE (Gehring & Paassen 2025) [T:99] [T:188]

BAWE human vs task-written essays (16/32): ours 1.000, GPTZero 1.000, Ghostbuster 0.959, Fast-DetectGPT 0.996,
DetectGPT 0.980, the paper's RoBERTa 1.000, intrinsic-dim 0.600, Desklib 1.000, OpenAI RoBERTa 0.795; vs DIPPER
paraphrases (16/16): 1.000, 1.000, 0.863, 1.000, 0.918, 0.906, 0.641, 1.000, 0.992. **In-distribution for us** (other
GEDE questions are training rows; 725 GEDE AI essays are training rows in corpus_essays) and for the paper's RoBERTa;
samples are small [T:88] [T:99]. "Improve-human" (student essay improved by an LLM), likely / possibly / profile
likely / profile possibly / GPTZero / Desklib / RoBERTa: BAWE (32) 0/0/3.1/21.9/40.6/96.9/12.5; argument-annotated
(38) 0/21.1/34.2/78.9/23.7/100/39.5. All 55 GEDE human essays in the cache were "likely human-written" [T:209].

### 4.9 Russell et al. 2025, 300 magazine/news articles (150 human / 150 AI) [T:99]

| | ours likely | ours possibly | Pangram | GPTZero | Binoculars | Desklib (here) | RoBERTa (here) | expert majority |
|---|---|---|---|---|---|---|---|---|
| claude (30) | 90.0 | 100 | 100 | 96.7 | 93.3 | 100 | 3.3 | 100 |
| gpt-4o (30) | 93.3 | 100 | 100 | 100 | 100 | 100 | 36.7 | 100 |
| humanized o1-pro (30) | 60.0 | 96.7 | 90.0 | 46.7 | 6.7 | 100 | 0.0 | 100 |
| o1-pro (30) | 83.3 | 93.3 | 100 | 76.7 | 73.3 | 100 | 0.0 | 96.7 |
| paraphrased gpt-4o (30) | 40.0 | 80.0 | 100 | 100 | 60.0 | 100 | 3.3 | 100 |
| all AI (150) | 73.3 | 94.0 | 98.0 | 84.0 | 66.7 | 100 | 8.7 | 99.3 |
| human false positives (150) | 0.0 | 0.0 | 2.0 | 0.7 | 1.3 | 66.0 | 0.7 | 0.0 |

AUROC: ours 1.000, Pangram 0.998, GPTZero 0.997, Desklib 0.997, RADAR 0.681, RoBERTa 0.634. Other detectors' runs are
from January 2025 (published labels) [T:99].

### 4.10 2026 AI Detector Benchmark (GPTHumanizer), 1,000 web texts [T:99] [T:214] [T:806]

| words | detector | accuracy | AI detected | human FPR |
|---|---|---|---|---|
| all | ours likely (992 scored) | 94.7 | 89.4 | 0.0 |
| all | ours possibly | 97.7 | 95.6 | 0.2 |
| all | GPTHumanizer (published) | 98.0 | 96.0 | 0.0 |
| all | GPTZero (published, 998) | 98.7 | 99.6 | 2.2 |
| all | ZeroGPT / Sapling (published) | 88.2 / 88.6 | 94.8 / 96.6 | 18.4 / 19.4 |
| all | Desklib (here) / RoBERTa (here) | 83.4 / 46.1 | 92.4 / 4.2 | 25.6 / 12.0 |
| 50-200 | ours likely / GPTHumanizer / GPTZero | 95.6 / 95.3 / 96.7 | 91.3 / 90.7 / 99.3 | 0.0 / 0.0 / 6.0 |
| 200-500 | ours likely / GPTHumanizer / GPTZero | 96.2 / 99.0 / 99.2 | 92.5 / 98.0 / 99.5 | 0.0 / 0.0 / 1.0 |
| 500-1000 | ours likely / GPTHumanizer / GPTZero | 91.7 / 99.3 / 100.0 | 83.3 / 98.7 / 100.0 | 0.0 / 0.0 / 0.0 |

Published numbers come from the benchmark README (commit f802ae0), run 2026-05-14 by GPTHumanizer, itself one of
the products; ours AUROC 0.9996 (8 texts too short); Desklib AUROC 0.944, RoBERTa 0.424 [T:99] [T:214] [T:806].

### 4.11 Verified caveats on "how good compared to others"

* At its operating point ours catches fewer AI texts than some detectors at the same or a slightly higher FPR:
  GPTHumanizer 96.0% at 0% (ours 89.4% at 0%), GPTZero 99.6% at 2.2%; Russell: Pangram 98.0% at 2.0% (3/150),
  GPTZero 84.0% at 0.7% (1/150) vs ours 73.3% at 0%; Liang college essays: GPTZero 100% at 1.4% (1/70) vs ours 96.8%
  [T:88] [T:99].
* But GPTZero catches fewer o1-pro (76.7 vs 83.3) and humanized o1-pro texts (46.7 vs 60.0) than ours, and Desklib
  flags 66% (99/150) of Russell's humans, so its 100% there means little [T:981].
* The 2023 detectors flagged 48.4-75.8% of the TOEFL essays (mean about 61%); Pangram v3.2 flags 0%, so near-zero
  FPR there is not unique to ours [T:88].
* Threshold-free, ours matches or beats every other detector on the same items except on the two sets of AI essays
  imitating students (Kaggle: Desklib 0.974 vs 0.919; few-shot: 1.000 vs 0.998) [T:866] [T:240]; on Liang's
  TOEFL-polished pair Desklib is 0.970 vs ours 0.969 [T:406].
* The largest win (ASAP, AUROC 1.000 vs Desklib 0.885) uses the project's own Claude pipeline as the AI side [T:973].

---

## 5. Experiments: adopted and rejected

| experiment | outcome | numbers | source |
|---|---|---|---|
| Modern probes (humans vs current chat models only) | adopted | held-out TPR at 1% threshold 29% -> 46%; Claude TPR at 5% threshold 39% -> 79% (`results/exp/ablate.json`, earlier model) | [T:71] |
| SeqXGPT-style CNN over token statistics (`seq`, `exp_seq.py`) | rejected (OOF data only) | +0.0005 AUROC (`results/exp/seq.json`) | [T:71] [T:469] [T:973] |
| Student writing split by author instead of one family | rejected | held-out FPR at 1% threshold 0.1% -> 4.0% (`ablate2.json`, earlier model) | [T:71] [T:515] |
| Student-safe thresholds (max over references) vs pooled | adopted | shipped: pooled 1% flags 7.0% of OOF student writing vs 0.96%; held-out human FPR 0.47% vs 0.07% | [T:474] |
| Isotonic calibration | replaced by Platt | coarse probability steps on small training sets | [T:460] |
| Assistant-context features, typography features, colsample 0.5, news/typographic humans, 12 humanizer tools | adopted (after looking at held-out results) | numbers in `results/exp/assistant_gain.json`, `ablate*.json` etc.: **not recorded** here | [T:727] [T:973] |
| Length proxy | removed (OOF data only) | not recorded | [T:973] |
| Model A (no 2025-26 frontier data) vs B | B shipped | held-out plain 2024-26 chunks (1,102): AUROC 0.9965 -> 0.9978, detection at held-out humans' 1% FPR 94.9 -> 96.4%; per family +0.7 (Claude) to +3.5 points (Qwen) | [T:981] |
| School-essay training data round (6,031 essay rows + 480 Claude docs) | adopted (shipped) | see 3.1, 3.3 | [T:88] [T:233] |
| Essay weighting k (essay rows x k in training) | first adopted on overstated evidence, then reverted; shipped k = 1 | see table below | [S] [T:495] |
| Few-shot student imitations as training data | rejected | see below | [T:720] [T:784] |
| PELIC as an extra false-positive set | dropped (could not download) | – | [T:385] [T:397] |

Essay weighting (`scripts/exp_essay_weight.py`, results/exp/essay_weight.json), thresholds by `threshold_at_fpr`
[T:495]:

| variant | school_essays OOF AUROC | r14 ASAP Claude (112) detected at held-out humans' 1% FPR | held-out AI outside essay groups (3,046) detected / AUROC |
|---|---|---|---|
| shipped (k = 1, report) | 0.9256 | 94.64% | 92.06% / 0.9947 |
| essay_w1 | 0.9240 | 94.64% | 91.56% |
| essay_w1_r2 | 0.9247 | 93.75% | 91.69% |
| essay_w3 | 0.9174 | 91.96% | 90.97% |
| essay_w6 | 0.9096 | 91.07% | 90.81% |
| essay_w6_r2 | 0.9139 | 91.07% | 90.58% |
| essay_w10 | 0.9063 | 90.18% | 90.05% |

* k = 6 raised detection on the up-weighted datasets' own test splits but generalised worse in both runs; human
  essays sat closer to the thresholds [T:495]. Conflict: earlier text said "94-95% -> 92%" (interpolated quantile,
  15/1,486 humans = 1.01% FPR); the repo-convention value is 91.1% (102/112 in both 6x runs vs 106 and 105/112 for
  1x) [T:406] [T:495].

Few-shot student imitations (target: the Kaggle base-model weakness):

* Generation [S] [T:280] [T:580] [T:812] [T:819] [T:833] [T:862]: four local GGUF models (4-bit Docker Hub `ai/`
  builds) served by llama.cpp `llama-server`: Llama 3.2 3B Instruct (seed 201, port 8191), Granite 4.1 3B (202,
  8192), SmolLM3 3B (203, 8193), Qwen3.5 4B (204, 8194); 50 essays each, `--threads 2`; raw `/completion` (no chat
  template) with three training PERSUADE essays on one of the ten PERSUADE prompts the Kaggle test does not use, then
  "Essay 4:"; temperature 1.0-1.6, min_p 0.05, top_k 0, top_p 1.0; request seed = seed*1000+i; examples cut at a
  paragraph boundary (`first_words()`); rejected if copying (>= 25 shingles with one example or > 10% overall), under
  120 words, or starting another essay. A gemma4 e2b model directory was present but marked REMOVED.
* Outcome: 200 generated, 185 accepted (10 copies, 3 too short, 2 another essay heading; granite 46, llama 49, qwen
  41, smollm3 49); median 342-385 words per model (counted before the last llama and smollm3 essays) [T:672]
  [T:681] [T:830].
* Training corpus: `build_fewshot_corpus.py` writes corpus_fewshot.jsonl (one chunk per essay; drops chunks sharing
  >= 10 shingles with human training rows: 0 dropped) and corpus_kaggle_eval.jsonl (<= 120 per Kaggle generator + 500
  humans, crc32 order; 1,664 rows) [S] [T:328] [T:681] [T:866]. Experiment training set 19,558 rows, test 9,805 [T:699].
* Adoption criteria were written before results (both runs same direction; base-model generators +0.02 AUROC pooled
  and within prompt; no losses elsewhere on Kaggle > 0.005; held-out AUROC not lower by > 0.001, TPR at own 1%
  threshold not lower by > 1 point, FPR not higher; no human population's 'possibly' share up > 0.5 points; school
  essays OOF AUROC not lower by > 0.003; ASAP Claude and other held-out AI not lower by > 1 point) [T:691].
* Results, base -> fewshot, run 1 / run 2 [T:720] [T:755]: mean AUROC of the four Kaggle base-model generators
  0.8135 -> 0.8106 / 0.8126 -> 0.8115 (within prompt 0.8038 -> 0.7981 / 0.7999 -> 0.7987; TPR at Kaggle humans' 1%
  FPR 15.6 -> 14.2% / 14.6 -> 13.3%); held-out AUROC 0.9947 -> 0.9944 in both; 'likely' threshold rose (5.59 -> 5.83
  / 5.35 -> 5.55) and held-out detection at it fell 66.2 -> 63.0% / 71.0 -> 68.4%; school-essay OOF AUROC 0.9236 ->
  0.9304 / 0.9239 -> 0.9289; profile 'possibly' flags on Liang TOEFL chunks 4/76 -> 9/76 and 4/76 -> 8/76.
  **Not adopted** [T:784]. The 185 essays became an evaluation set (4.5) [T:840].

---

## 6. The overfitting/contamination audit of 2026-11-07

### 6.1 Setup

The user asked whether the model is overfit and cares mainly about detection of top models (Claude, ChatGPT, Gemini,
DeepSeek, Grok, GLM, Llama) [T:925]. A workflow ran five audits (contamination, per-model detection,
generalisation, test-set reuse, models and tools), each recomputed by an independent verifier from cached scores
only (no model loaded) [T:950]. Verifier verdict counts: contamination 26 confirmed / 8 corrected / 1 unverifiable;
per-model 15 / 10 / 1 refuted; generalisation 16 / 11 / 3 unverifiable; reuse 24 / 10 / 1 unverifiable; models and
tools 17 / 9 / 1 refuted [T:973].

### 6.2 Contamination (text level) [T:967] [T:973]

* 10,375 evaluation documents (via `eval_docs.load_set`) scanned against all 19,373 training rows with 8-word
  shingles: outside GEDE no document shares >= 30% of its shingles with training (best row or union); the largest
  share of a training row found in a document is 44.9%; overlaps are stock phrases, letter templates, quotations of
  PERSUADE source articles, formulaic PaLM openings. Held-out 4,889 rows clean (5 of 3,403 AI rows share >= 10)
  [T:967] [T:973].
* GEDE's full file has 50 near-duplicates (25 human / 23 AI / 2 mixed) and 25 partial copies, all inside the 359
  answers the comparison drops; the 191 reported items share at most 4 shingles. Quoting
  `results/docs_eval/gedecmp__bundle.json` directly (all 529 items, at least 144 on training questions) would
  overstate the result [T:967] [T:981].
* Kaggle: shared >= 3 / >= 10 shingles: human 650/304 of 1,500, AI 681/187 of 2,209 (source-article quotations);
  training holds the Kaggle prompts (Face on Mars 57/19, Exploring Venus 34/13, Driverless cars 81/24, FACS 82/29,
  Seagoing Cowboys 61/34 human/AI rows) and 327 PaLM/Bard/Gemini-1.x AI rows; DAIGT supplies PaLM/Gemini-1.0 essays
  on the Kaggle prompts [T:967].
* No training row is derived from a test text; groups do not straddle splits; HumanizerBench source samples
  (43/42/101) do not cross. Weak links: one Claude "mirror" training essay was written for a GEDE question that is
  reported (gede:BAWE:549); 8 of the 185 few-shot essays copy short spans (at most 20 shingles) from their own
  example essays (training human rows) [T:967] [T:973].
* Recomputed without overlapping documents: held-out AUROC 0.9949, 69.6% / 84.9%; Kaggle AUROC 0.916-0.922; all 0%
  FPRs and 1.000 AUROCs hold [T:967] [T:973].
* **Verifier corrections**: dropping every document with >= 3 shared shingles lowers the weak results (Kaggle likely
  8.9% -> 5.1%; few-shot 5.9% -> 4.3%; fullia 11/39 -> 8/31); Kaggle essays whose phrasing matches an AI training
  essay are caught 33.7% vs 5.1% without overlap, i.e. same-prompt, same-family training helps. Training holds more
  benchmark-family text than first stated: GPT-4o 54 rows (not 38) plus 396 GPT-4o-mini; GPT-5: 12 original + 36
  GPT-5.x + 186 humanized GPT-5.5 rows (the printed correction is cut off after "186 humanized GPT-5.5 ro"; the
  per-model table gives gpt-5.5 21 (+186) [T:981]). A word-similarity paraphrase check found no rewrites (closest
  pair outside GEDE 0.76, same-prompt essays; the 191 reported GEDE items peak at 0.42) [T:973].

### 6.3 Per-model detection tables [T:981] (with the verifier's corrections applied)

Whole documents, default thresholds, unmodified text unless noted ("same-version" = training rows of that model):

| family | model (set; status) | n | likely | possibly+ | AUROC | same-version train rows |
|---|---|---|---|---|---|---|
| Claude | claude-3.5-sonnet (bench2026; held out) | 27 | 100 | 100 | 1.000 | 21 |
| Claude | claude-3.7-sonnet (bench2026) | 42 | 97.6 | 97.6 | 1.000 | 156 |
| Claude | claude-sonnet-4 (bench2026) | 46 | 100 | 100 | 1.000 | 6 |
| Claude | claude-sonnet-4.5 (bench2026) | 36 | 97.2 | 97.2 | 1.000 | 7 |
| Claude | "claude" (Russell) | 30 | 90.0 | 100 | 1.000 | unknown |
| Claude | Claude 5.x ASAP essays (project, 4 x 12) | 48 | 58.3-83.3 | 91.7-100 | 1.000 | 762-1,365 |
| Claude | Claude 5.x complete IB documents (project) | 39 | 28.2 | 84.6 | 1.000 | 762-1,365 |
| OpenAI | gpt-5-chat-latest (bench2026) | 34 | 97.1 | 100 | 1.000 | 4 (reasoning gpt-5) |
| OpenAI | gpt-4o (bench2026 / Russell) | 36 / 30 | 91.7 / 93.3 | 100 / 100 | 1.000 | 54 |
| OpenAI | gpt-3.5-turbo-0613 (bench2026) | 46 | 91.3 | 95.7 | 1.000 | 1,194 |
| OpenAI | gpt-4.1 (bench2026) | 42 | 88.1 | 92.9 | 1.000 | 2 |
| OpenAI | o3 (bench2026) | 42 | 81.0 | 90.5 | 0.999 | 5 |
| OpenAI | gpt-5-mini (bench2026) | 31 | 71.0 | 87.1 | 1.000 | 4 |
| OpenAI | o1-pro (Russell) | 30 | 83.3 | 93.3 | 1.000 | 0 |
| OpenAI | paraphrased gpt-4o / humanized o1-pro (Russell) | 30 / 30 | 40.0 / 60.0 | 80.0 / 96.7 | 1.000 | – |
| OpenAI | gpt-6-luna, entry tier (SlopBench essays) | 43 | 97.7 | 97.7 | 1.000 | 0 |
| OpenAI | GPT-4 imitating students (Kaggle chat-gpt) | 104 | 34.6 | 62.5 | 0.999 | 124 |
| OpenAI | gpt-4o-mini (GEDE; IN-DISTRIBUTION) | 95 | 100 | 100 | 1.000 | 396 |
| Gemini | Kaggle base Gemini 68B / 27B (2023-24) | 368 / 157 | 0 / 0 | 0 / 0.6 | 0.935 / 0.944 | 0 |
| Gemini | Kaggle instruction-tuned 68B / 27B | 67 / 49 | 7.5 / 14.3 | 62.7 / 77.6 | 0.978 / 1.000 | 0 |
| Gemini | **no whole-document test of any 2024-26 Gemini** | – | – | – | – | – |
| DeepSeek | deepseek-chat (bench2026) | 42 | 73.8 | 95.2 | 1.000 | 0 |
| DeepSeek | deepseek-v4.1-flash (SlopBench) | 44 | 97.7 | 100 | 1.000 | 2 |
| xAI | grok-4 (bench2026) | 36 | 97.2 | 100 | 1.000 | 2 |
| GLM | glm-5.3-flash (SlopBench) | 39 | 97.4 | 100 | 1.000 | 0 |
| Llama | llama-4-maverick (SlopBench) | 39 | 92.3 | 100 | 1.000 | 4 |
| Llama | Llama-3.3-70B-Instruct (GEDE; IN-DISTRIBUTION) | 95 | 93.7 | 98.9 | 1.000 | 252 |
| Llama | llama3.2-3b few-shot imitation | 49 | 16.3 | 40.8 | 1.000 | 0 |
| Qwen | qwen3.8-flash (SlopBench) / qwen3.5-4b few-shot | 44 / 41 | 97.7 / 2.4 | 97.7 / 4.9 | 1.000 / 0.998 | 0 |
| Mistral | mistral-small-2603 (SlopBench) | 40 | 100 | 100 | 1.000 | 0 |
| Kimi | kimi-k2-0905-preview (bench2026) | 40 | 77.5 | 87.5 | 0.997 | 2 |

Chunks (held-out third-party sources, unmodified 2024-26 models, vs the 1,486 held-out human chunks): Claude 296,
92.6% likely (AUROC 0.999); xAI 39, 92.3%; OpenAI 381, 83.5% (gpt-4o on MIRAGE 56.5%, n=23); Qwen 28, 82.1%; Kimi 41,
78.0% (AUROC 0.982); DeepSeek 99, 75.8%; Gemini 128, 68.8% (2.5-flash 88.0%, 2.0-flash-lite 50.0%, 2.0-flash 34.8%);
project Claude 5.x held-out batches 1,462 chunks, 69.8% (1,021/1,462; includes 195 red-team chunks at 54.4% and 53
rewrite chunks; without them 876/1,214 = 72.2%) [T:981].

Ranking, same-benchmark only (verifier correction): bench2026 Claude 98.7% (149/151) about equal to Grok 97.2% >
OpenAI 85.9% (159/185) > Kimi 77.5% about equal to DeepSeek 73.8%; SlopBench Mistral 100, DeepSeek, Qwen and GPT-6
Luna 97.7, GLM 97.4, Llama 92.3 (confidence intervals overlap); Gemini in neither set and lowest on shared MIRAGE
prompts and in OOF fiction (40%) [T:981]. Per-model n is 27-46, so each figure is about +/-10-15 points [T:973] [T:995].

Other corrected findings [T:973] [T:981]:

* Training text volume vs detection: pooled Spearman rho 0.03 (p 0.89) over 22 model-by-dataset rows (against median
  logit rho 0.43, p 0.046), but within bench2026 rho 0.51-0.54 (p about 0.06-0.07, n 13): underpowered either way
  [T:973] [T:981].
* Held-out 'likely' rates are higher than out-of-fold rates for almost every group (OpenAI 36.9% -> 64.7%, all
  non-project AI 39.4% -> 69.4%), so the project-Claude comparison 66.3% OOF vs 69.8% held out shows nothing about
  in-distribution behaviour; the held-out set's 2026 non-Claude text is 361 chunks (mostly humanized rewrites) at
  57.3% 'likely' [T:973].
* Held-out chunks by model (reuse verifier): gemini-2.0-flash 35%, gemini-2.5-flash 88%, grok-4 94%, DeepSeek
  74-81%; humanized or paraphrased rewrites fall to 50-61% [T:973].
* Real source-level adaptation: HumanizerBench unseen-tool outputs, A -> B: Gemini 50.0 -> 92.9% (n 14), Claude 42.9
  -> 61.9% (21), OpenAI 71.4 -> 92.9% (14); seen-tool rows: Gemini 36.7 -> 75.5% (49), Claude 46.5 -> 77.2% (101),
  OpenAI 42.0 -> 72.0% (50) [T:981].
* Model A still contains all 4,278 project Claude rows, so A vs B cannot test the Claude-heavy training [T:973].
* Refuted: "every 2025-26 non-Claude model has 0-25 training rows": gemini-3.5-flash-lite 40 (+38 humanized),
  3.1-flash-lite 38 (+38), 3.5-flash 21 (+206), gpt-5.5 21 (+186), gemini-2.0-flash 158; 2026 "version unspecified"
  ChatGPT / DeepSeek / Grok rows 40 / 42 / 38 (+41 / 39 / 37) [T:981].
* Flagship fiction already has OOF scores (CV by dataset family): 291/400 = 72.8% likely; flagship rows 162/221 =
  73.3%; Gemini Pro/Argon 8/22 likely (12/22 possibly), Gemini 2.5+ Flash 3/10, all Gemini 17/42 = 40%; Claude Opus
  4.x/5.x 29/36; GPT-5.1+/6 17/23; Grok 4.x 18/19; DeepSeek V4 6/10; GLM-5.x 6/10; Qwen Max/3.5+ 12/15; Kimi K2.5+/K3
  8/10; Mistral Large/Medium 11/14; Llama 4 8/9; Muse 8/8 [T:981].
* Model identities (web, 2026-11-07): GPT-6 tiers Astra (top), Sol (middle), Luna (entry), Sept 22, 2026; Gemini 4
  Argon (announced Sept 30, 2026) is Google's flagship; Grok 4.7 reported Sept 2026; Meta's current flagship line is
  the closed Muse Spark (from Apr 2026); "Muse Wonder" and Kimi K3 could not be confirmed [T:981].
* Flagships with **no test text** in the repository: Claude Opus 4, 4.1, 4.5, 4.6, 4.8, Sonnet 4.6, Opus 5, Fable 5;
  GPT-6 Astra, GPT-5.6/5.4/5.2/5.1, 5 Pro, o3-pro, o4-mini, o1, GPT-4.5, gpt-oss; Gemini 4 Argon, 3.1 Pro, 3 Pro, 2.5
  Pro, 3.7 Flash; DeepSeek V4-Pro, V4-Flash, V3.1, V3.2; Grok 4.7/4.6/4.5/4.20/4.1 Fast/4 Fast/3; GLM 5.3/5.2/5.1/5/4.7/
  4.6/4.5; Llama 4 Scout, Muse Spark 1.1-1.3, Muse Wonder; Qwen 3.8/3.7/3.6 Max, 3.6 Plus, 3.5-397B, 3-Max, 3-235B;
  Mistral Large 3/4, Medium 3.x; Kimi K3, K2.5, K2-Thinking, K2 (Jul 2025) [T:981]. Also with no text at all: Claude
  Mythos 5.1, GPT-6.1 Terra, every GPT "-pro" tier, Gemini 4 Carbon, Gemini 3.6 Flash, Gemini Omni, GLM-5.3 Prime,
  Qwen3.8-Max-0902/Prime, Muse Wonder Full, Kimi K3.1 Pro [T:973].

### 6.4 Generalisation [T:973]

* No sign of overfitting to the project's Claude pipeline: external held-out Claude caught more often than project
  batches (chunks 92.6%, 274/296, vs 72.2%, 915/1,267; documents 97.2%, 176/181, vs 76.9% of 376 rebuilt documents;
  ASAP 68.8%; IB documents 11/39). OOF claude_gen 70.2% vs held-out 72.2%. External Claude 5.x evidence is at most
  about 25 rows. Seen vs unseen prompts made no measurable difference (80.3% vs 78.8%) [T:973].
* OpenAI modern unmodified text: 87.5% OOF, 91.8% in-distribution test, 83.7% held-out external (n 567/97/374), AUROC
  about 0.999; older unmodified held-out 69.4% (261/376) [T:973].
* Distribution-match optimism is on the human side: essays from populations in training score 0.6-1.3 logits lower
  than when their family is unseen; on unseen populations the profile's 'possibly' flags about 1-2% of chunks (OOF)
  and 3-6% of documents (Liang's own TOEFL set 4/91; SlopBench's copy 5/91; SlopBench 8/249). The school-essay AUROC
  gap (0.994 in-distribution vs 0.926 OOF vs 0.919 Kaggle) comes from OUTFOX's old small generators; modern chat
  models on school essays reach about 1.000; their optimism is in detection at the threshold (Llama-3.3 77.6% ->
  91.0%, gpt-4o-mini 93.6% -> 96.2%) [T:973].
* Claude is 45% of AI training rows and 64-71% of 2024-and-later chat-model rows; DeepSeek/Kimi's lower bench2026
  scores are not explained by text length [T:973].
* Verifier corrections on prompts: exact prompt reuse between held-out and training Claude batches is 33-35 of 194
  (not 41), the rewrites use two templates, and the claimed topic-similarity gap (0.10 vs 0.14) does not reproduce:
  held-out topics are as close to training as training batches are to each other (about 0.14-0.20) [T:973]. The
  "older OpenAI unmodified" held-out bucket the auditor gave (286/533) included 150 prompt-engineered evasion texts
  and 7 rows of a 2026 GPT [T:973].

### 6.5 Test-set reuse and selection [T:973]

* Git history: 88 commits, 2026-10-21 08:11 to 10-28 18:01. All 1,486 held-out humans come from nine families already
  held out at interim3 (10-21 13:00). At least 30 trained variants (corrected from 28) were scored on held-out rows
  before the shipped configuration was fixed (10-27 17:28); interim.json / interim2.json (commit a18b38f) scored
  bench2026, Liang and human_detectors from 07:20 on 10-21 [T:973].
* Decisions that looked at held-out test data: assistant-context features, modern probes, typography features,
  colsample 0.5; rejecting author-level CV; adopting student-safe thresholds after seeing pooled held-out FPR 1.28% /
  6.9% and human_detectors FPR 6.0% / 26.8%; adding news/typographic humans and 12 humanizer tools after top-60
  held-out error dumps; 22 held-out rows removed by hand after the interim3 dump (including the only two held-out
  humans above interim3's 1% threshold); held-out HumanizerBench shrank 249 -> 113 -> 49. OOF-only decisions: the
  CNN rejection, the length-proxy removal, the repeated-paragraph filter [T:973].
* Liang/bias, Russell/humdet and bench2026 are the same items as reused held-out families (613/746, 287-296/300,
  996-998/1,000 documents contain a held-out chunk). Report-only (clean) sets for the shipped model: Kaggle,
  PERSUADE, ELLIPSE, ASAP humans, few-shot, fullia, and in effect IB and textbook (IB and textbook were checked 3-4
  times but never cited for a decision). ASAP's Claude side was cited by name for one decision (the essay-weight
  revert), but (verifier correction) its rows are also inside the held-out aggregate behind three decisions [T:973].
* Other reuse-verifier corrections: 27 commits mention 'held-out' but only about 18 cite held-out numbers; at
  least three OOF-only decisions, not two (the repeated-paragraph filter, commit 242e96e, added) [T:973].
* Optimism measured: regrouped HumanizerBench rows would lower held-out 'likely' 69.6% -> 68.3%; the zero-FPR claims
  depend more on reuse (pooled thresholds give 0.47% / 3.63%). The pre-registered red-team set fell from 39/54 (r12)
  to 24/54 likely [T:973].

### 6.6 Models, tools and environment [T:973] [T:977]

* huggingface.co reachable on 2026-11-07 (API 200; RAID README 307); disk 1.7 GB available (ext4 reservation, about
  230 GB nominally free; project 20 GB: models 16, results 2.0, data 2.4 GB); 4 CPUs, 15 GB RAM, no GPU [T:973]
  [T:977].
* The repo already held about 5,600 unscored texts from current non-Anthropic models (lechmazur and EQ-Bench
  stories); the local lechmazur `.zst` decodes with installed backports.zstd (12,255 stories, 47 models, none from
  Sept-Oct 2026); the lechmazur repository HEAD's `stories_wc/` has 400 stories per model for GPT-6 Astra, Gemini 4
  Argon, Grok 4.7, Muse Wonder, Mistral Large 4 and Kimi K3.1 Pro [T:973].
* New public 2026 data: mild-rgb ELI5/AITA (2,900 AI texts each from seven 2026 models), textsightai, HumanizerBench's
  November cycle. M4GT-Bench is not a gated HF set (401 = missing/private repo; data on Google Drive). GitHub dataset
  URLs could not be reached from that session (403) [T:973].
* One OpenRouter key covers all ten vendors: about $79-80 at listed prices ($85 with the fee) for 300 documents from
  each of 31 current models, before reasoning tokens [T:973].
* Smaller verifier notes: huggingface_hub was already installed; Claude Mythos 5.1 is an API model with vetted access
  only; DeepSeek V4.1 Flash (Sept 10) is also a September release, and DeepSeek has retired V4-Flash and routes V4-Pro
  to V4.1-Flash; the ASAP Claude 5.x essays (33/48 'likely') are document-level evidence the auditor left out [T:973]. The model list
  came from the OpenRouter catalog (fetched 2026-11-07), Anthropic's docs and web-search news summaries; WebFetch
  could not open OpenAI's or most other vendors' sites [T:973].

---

## 7. Operational lessons: bugs, failures and fixes

| problem | what happened | fix / rule | source |
|---|---|---|---|
| OOM kills | the memory cgroup killed `llama-server` twice (pid 14105, anon-rss 8.0 GB: llama3.2's "connection dropped"; pid 19951, 6.1 GB: smollm3 at 34/50); the client saw `RemoteDisconnected`; RAM 16 GB shared with other jobs | at most 3 model-loading processes; retry with server health check; resume chain; keep heavy jobs off while generating; check `dmesg` | [S] [T:576] [T:580] [T:586] [T:595] [T:661] [T:664] |
| Resume after failure | `run_fewshot_gen.sh` printed "fewshot generation FAILED" (16:09); `resume_fewshot_gen.sh <pid>` waited for the pid, resumed models with < 50 files (gen_fewshot skips done essays) and printed "done (after resume)" (17:15) | downstream runner uses the **last** status line | [T:280] [T:286] [T:655] [T:681] [T:862] |
| pgrep/pkill self-match | a pgrep in a background launch matched the bash wrapper, so a memory guard watched the wrong PID; later a `ps` piped into `grep` matched the `sh -c` wrapper's text | never put the pattern in the same command line; kill by PID | [S] [T:611] [T:614] |
| Editing running shell scripts | the rule is among the summary's standing constraints; no incident behind it is described in the surviving sources; afterwards `run_fewshot_exp.sh` was edited only while it was still queued, not running | do not edit a script while `sh` runs it; kill it first | [S] [T:304] [T:610] [T:614] |
| Cross-process nondeterminism | training is deterministic within a process, not across | repeat experiments as separate processes (`--run-tag _r2`) and compare within a run | [S] [T:163] [T:286] |
| Partial baseline runs | Desklib Kaggle numbers in the README came from a preliminary comparison when Desklib had scored 702/1,500 humans and 1,048/2,209 AI | caches carry `complete`; incomplete columns labelled "partial"; records without sha re-scored | [S] [T:88] [T:775] [T:806] |
| Interpolated vs threshold_at_fpr FPR | matched-FPR and experiment numbers used `np.quantile` (0.25%: 4 humans through = 0.27%; essay-weight 1%: 15/1,486 = 1.01%) | `threshold_at_fpr`, strict `>`, in `exp_essay_weight.py` and `exp_fewshot.py`; summaries recomputed | [T:88] [T:406] [T:480] [T:489] [T:495] |
| Overlap claims | "share no text with any row of our corpora" was false (2.8) | scan every corpus row before claiming; describe exceptions | [S] [T:115] [T:139] [T:145] |
| Wrong model's numbers | previous-model IB numbers were reported as shipped; caught by a fingerprint check | score caches carry the bundle fingerprint; never mix | [S] [T:731] [T:806] |
| Adoption on overstated evidence | essay weighting adopted, then reverted (bundle restored from git) | write adoption criteria before results; judge generalisation, not up-weighted test splits | [S] [T:691] |
| README claim errors | two verification passes confirmed 20 + 6 problems (26 claims) | independent check of every number against data files | [T:88] [T:406] [T:923] |
| Unreproducible corpus build | build_essays.py read the later round-13 corpora | filter only against corpora listed earlier in CORPORA; verify byte-identical rebuild | [T:406] [T:450] [T:549] |
| Undocumented intermediate | `assistant__qwen3-0.6b.final.pkl` came from `final_run.sh` (merge of base, .pkl, .s1 stores; 21,396 rows), missing from the README | document every step that writes a file a later step reads | [T:406] [T:425] |
| Wrong commands | `build_corpus.py ...` for r13 (takes no arguments); brace lists `--set {a,b}` / `--det {a,b}` break argparse; `--summarize` only re-summarises | one `--set` / `--det` per run; correct script names | [T:88] [T:406] [T:515] |
| Early features for rows rebuilt later | extract.py skips ids already in its `.part` stream, so features of different text could be reused | save the rows the early features were made for; `cmp` them before running; coverage check after merging, abort on any missing row | [T:290] [T:307] [T:623] |
| Rows left out for lack of features | the shipped training run, and every experiment run on the same data, logged `corpus rows without features (left out)`: 2,198 AI training rows, 1,096 human and 1,047 AI test rows; the sources neither explain it nor treat it as a bug | not recorded; the only recorded guards are final_run.sh / final_run2.sh aborting when more than 50 rows that have PairScorer features lack assistant features, and run_fewshot_exp.sh aborting on any missing assistant feature | [T:88] [T:425] [T:623] [T:704] [T:708] |
| Container restart | final_run2 relaunched with `FROM=eval`, plus kaggle eval_docs and waiters; caches resumed | resumable `.part` streams, atomic writes (`.tmp` + `os.replace`), `FROM=` entry points | [S] [T:47] [T:163] [T:290] |
| Other small bugs | variable `rep` shadowed in exp_essay_weight; regex double-escaped in a test (`r"\\S+"`); `_provenance.tsv` CRLF normalised by an edit (original bytes restored); workflow script parse error (`\\'s` in a template literal) | – | [S] |
| Harness limits | foreground `sleep` is blocked (use a background wait or Monitor); a background wait was killed at its 2-hour limit (timeout 7,200,000 ms) | re-arm long waits | [T:310] [T:646] [T:653] |
| Network | huggingface.co and registry.ollama.ai blocked during the build (HF reachable by 2026-11-07); Git LFS objects not served anonymously | check reachability first; pick GitHub-hosted sources | [S] [T:364] [T:374] [T:977] |
| Disk | 1.7 GB left of the session allowance on 2026-11-07 | plan disk for models (16 GB then) and features | [T:977] [T:973] |
| Dashboard check | the dashboard artifact's built-in page check never recorded a result | do not claim the page works | [S] [T:274] [T:278] |
| **Total loss** | the cloud machine was deleted while idle; nothing had been pushed (repo had no remote); only the transcript since the 2026-10-28 compaction survived (7 Write/Edit calls on 5 files recorded, so the code cannot be restored from it) and the dashboard with its 13 data tables | commit and push after every milestone | [S] [T:1016] [T:1031] [T:1052] [T:1055] |

---

## 8. Open problems and recommended next steps (as identified in the sources)

1. **Gemini coverage**: no whole-document test of any 2024-26 Gemini; weakest family on chunks (68.8%; 2.0 Flash
   34.8%) and in OOF fiction (17/42) [T:973] [T:981] [T:995].
2. **Flagship models untested** (6.3 list); evidence for several families is only flash/small tiers, n 27-46 per
   model [T:973] [T:981] [T:995]. Ranking quality is near perfect for every tested model; the misses mostly fall just
   below the strict cut-off and get an "inconclusive" verdict [T:973] [T:995].
3. **OpenRouter API key**: covers all ten vendors; about $80-85 for 300 documents from each of about 31 current models;
   use it to build a held-out-per-model test set and to train on weak families (Gemini, DeepSeek, Kimi); the key goes
   through a secure form, never the chat [T:973] [T:995].
4. **Hugging Face**: reachable now; unlocks RAID and M4GT-scale benchmarks and bigger open models [T:977] [T:995].
5. **Bigger reader models / compute**: 7B observer-performer pairs (as behind the best published zero-shot detector)
   need more disk and RAM and ideally a GPU; the first build had none [T:995]. On 2026-11-07 about 9 GB could have been
   freed by deleting the small text-generation models of the few-shot test [T:995]. The user wants to rebuild on their
   own PC, which has more compute [T:1062].
6. **Free first step**: score the public short-story collections (lechmazur `stories_wc/`, EQ-Bench) that include
   several flagships, and the about 5,600 unscored texts already collected [T:973] [T:995].
7. **Student-imitation essays** (Kaggle base PaLM 2 / Gemini models; small-model few-shot) are the clearest weakness:
   ranked well (few-shot AUROC 0.998) but mostly below the student-safe thresholds; base-model Kaggle essays AUROC
   0.76-0.94 [T:65] [T:866]. Few-shot training data did not help; the pre-registered follow-up was "more or different
   few-shot data" [T:691] [T:784].
8. **A Desklib-like fine-tuned classifier**: not stated as a recommendation in the surviving sources. The evidence
   that would motivate one: Desklib v1.01 (a DeBERTa-v3-large classifier [T:775]) separates the Kaggle essays better (0.974 vs
   0.919) and catches 100% of the few-shot imitations at 3.1% FPR, but flags 8.5% of Kaggle humans, 21.4% of Liang's
   college essays, 53.8% of TOEFL essays and 66% of Russell's articles [T:93] [T:94] [T:99] [T:840] [T:981].
9. **Reduce selection optimism**: keep report-only test sets that no decision looks at; write adoption criteria
   first; the clean sets show weak detection of non-Claude student-imitating essays [T:691] [T:973].
10. **Re-check FPR on any new writer population** with known-human samples before use; no detector is proof
    [T:71].
11. **RAID leaderboard**: the only open public leaderboard; submitting is a public pull request with predictions
    (`scripts/raid_predict.py` was ready and tested); left to the user [S] [T:65] [T:923].
12. **Process**: about a week of compute last round went into re-downloading data, regenerating Claude text and
    feature extraction; push to the repo after every step [T:1055].

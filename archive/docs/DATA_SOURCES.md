# Data sources of the first build (recovered)

This file lists every dataset, benchmark and model that the first build of the detector used, and says where to get
each one again. The first build lived in `/home/user/ai-detector` on a cloud machine that has been deleted.

**Where this comes from.** Everything here comes from two files:
- the surviving session summary (2026-10-28);
- the transcript dump (2026-10-28 12:47 UTC onward), cited as `[record]` numbers of `transcript_dump.txt`.

A few details come from the recovered result CSVs in `archive/results/`.

**What was lost.** The build's own source list, `data/raw/_provenance.tsv`, recorded the URL, commit and licence of
every source, and so did `docs/datasets_catalog.md`. Neither file survived, and their contents never appeared in the
transcript, apart from three catalog lines (`[115]`: the table row for HART / truth-mirror and two bullets, one on
truth-mirror and one listing the essay datasets; see `archive/recovered_code/docs/datasets_catalog.md.fragments.md`).
As a result:
- Only five pinned commits are known (section 1).
- For every other source, the version the first build used is unknown.
- The "HEAD today" hashes below are what a download gives you now, not what was used.

**How the checks were run (2026-11-30, from this cloud machine).**
- GitHub: `git ls-remote <url> HEAD` through the proxy. The GitHub web pages and API return 403 here.
  - README and LICENSE files were read from `raw.githubusercontent.com`.
  - File trees were listed with blob-less clones (`--filter=blob:none --no-checkout`, nothing checked out or run).
- Hugging Face: `curl https://huggingface.co/api/{models,datasets}/<id>`.
- Docker Hub: `curl https://hub.docker.com/v2/repositories/ai/<name>/tags`.
- Other hosts: plain `curl`.
- `kaggle.com` returns HTTP 404 to curl for every page, including the home page, so no Kaggle URL could be checked
  from here. Kaggle URLs are marked UNVERIFIED and taken from other sources.
- A second, independent pass on the same day re-ran `git ls-remote` on every GitHub URL below (all answered, with
  the HEADs shown), the Hugging Face API on every model and dataset id (all 200), the Docker Hub tag lists and the
  Zenodo, arXiv and Cambridge URLs.

**Evidence codes** (column "Ev."):

| code | meaning |
|---|---|
| S | named in the session summary |
| T | named in the transcript (record number given) |
| R | named in a recovered result CSV (`archive/results/*.csv`) or recovered doc (`archive/docs/*.md`) |
| N | only the `data/raw` directory name survives. The repository is the one whose name matches it, found by search or prior knowledge and confirmed to exist. That this is the copy the first build cloned is an inference. |
| W | found by web search on 2026-11-30 |

**Reachability:** "OK `abc1234`" means `git ls-remote` answered, and gives today's HEAD. "HF 200" means the Hugging Face
API answered 200.

---

## 1. Commits recorded in the surviving material

| source | repository | pinned commit (as recorded) | check today |
|---|---|---|---|
| Kaggle "LLM - Detect AI Generated Text" released test essays | https://github.com/scrosseye/AI-Detection-Student-Writing | `c56894d` (2024-04-17) (S) | OK; HEAD is still `c56894d08de2…`, dated 2024-04-17 |
| 2026 AI Detector Benchmark (GPTHumanizer) | https://github.com/mattc95/2026-AI-DETECTOR-BENCHMARK | `f802ae0` (T [806]: published aggregates copied from its README at this commit) | OK; HEAD is still `f802ae0f346e…` (2026-05-15) |
| EditLens non-native data (`data/raw/EditLens-nonnative/`) | https://github.com/pangramlabs/EditLens | `05a588f` (S) | OK; HEAD is still `05a588f15d79…` (2026-03-23); `data/nonnative_english.csv` present |
| "Fixed by AI, Flagged as AI" (`data/raw/flagged/`) | https://github.com/Dek0rta/flagged | `be26fd3` (S) | OK; HEAD is still `be26fd3b6abe…` (2026-10-15); `results/scores/*.parquet` present |
| SlopBench results files (SlopTotal) | https://github.com/pablocaeg/sloptotal | `8b9f657` (S: "sloptotal results files") | OK. HEAD has moved on to `f5864bc` (2026-11-27). `8b9f657f01f7…` (2026-10-20) is still in the history, and `tests/eval/slopbench/` with `results-20260930.jsonl`, `results-short-*-20261001.jsonl` and `scores-held-out.jsonl` exists at that commit |
| PELIC learner corpus (tried, not used; section 10) | https://github.com/ELI-Data-Mining-Group/PELIC-dataset | `c4526ba` (2026-03-06) (T [352]) | OK; HEAD still `c4526ba` |

Other recorded identifiers:
- The Docker Hub model references and config digests of the local generators (section 7).
- The pickled feature stores and the bundle fingerprint `c32bc1473da2a6ec`, which identify the trained bundle, not a
  data source.
- Commits of the first build's own repository (for example `8b813cb`, `8ba19dd`, `e9d848a`, `7be3f8f` in the summary
  and transcript). That repository had no remote and was never pushed, so these commits cannot be fetched; they are
  not data sources.

---

## 2. Training data: the 36 public datasets in `data/raw`

`[347]` holds a full `ls` of `data/raw` (2026-10-28), with 51 entries:
- 36 public datasets, listed in this section;
- `frontier/`, a collection of 11 sources (section 3);
- 5 directories used for evaluation and comparison (section 4: `AI-Detection-Student-Writing`, `ASAP-AES`,
  `ELLIPSE-extra`, `EditLens-nonnative`, `flagged`; placing `ELLIPSE-extra` here is an inference, since its contents
  are not recorded);
- 4 directories of text generated in the project (section 8);
- 4 anonymised directories (section 9);
- `_provenance.tsv`.

The README says that `docs/datasets_catalog.md` listed "36 public datasets (GitHub-hosted) used for training/testing"
(R: `archive/docs/README_final.md`), which matches the 36 here. `scripts/build_corpus.py` unified them, with dedup,
caps and splits. Training used cross-validation by dataset family, so each dataset family is scored by models that
never saw it.

Role key:
- **train + in-dist test**: training rows plus an in-distribution test split, with counts from
  `archive/results/by_test_set.csv` and `[935]`.
- **held-out test**: no training rows. Most are also comparison sets (section 5); `ai-polished-text` and
  `chatgpt-student-essay-study` are not.
- **training pool, role not recorded**: listed in `data/raw`, but no test rows appear in the recovered results, and
  the train/unused split is not recorded.

| `data/raw/` directory | what it is / how it was used | canonical URL | check today | licence (as stated by the source) | Ev. |
|---|---|---|---|---|---|
| `LLM-AI-Generated-Text-Detection` | DAIGT v2 copy: "27k human PERSUADE essays + 17.5k AI" (T [115]). It contains `train_v2_drcat_02.csv` (101.9 MB) and the competition's `train_essays.csv`. Train + in-dist test (292 human / 183 AI test rows). Its PERSUADE essays (`meta.source == "persuade_corpus"`) are also the pool of the PERSUADE evaluation set (section 4, T [47]). It is one of the four essay sources that set the school-essay thresholds (T [469]). | https://github.com/toshan07/LLM-AI-Generated-Text-Detection (the original is the Kaggle "DAIGT V2" dataset; its Kaggle URL is UNVERIFIED) | OK `a07c1ee` | none in the repo; DAIGT v2's own terms UNVERIFIED | T, R, N, W |
| `OUTFOX` | 15.4k student essays (PERSUADE), each aligned with ChatGPT, davinci-003 and Flan-T5 essays, plus evasion attacks (T [115]). Train + in-dist test (204 human / 499 AI). School-essay reference source. | https://github.com/ryuryukke/OUTFOX | OK `8dd6bfd` | Apache-2.0 (repo LICENSE) | T, R, N |
| `ELLIPSE-Corpus` | ELLIPSE: about 6,500 essays by English learners, grades 8-12 (repo README). Train + in-dist test (871 human test rows, in subsets `train` (471) and `test` (400)). Also the pool of the 600-essay ELLIPSE evaluation set (section 4). School-essay reference source. The test file is a password-protected zip whose password is given in the repo README. | https://github.com/scrosseye/ELLIPSE-Corpus | OK `710963b` | CC BY 4.0 (repo README) | T, R, N |
| `Assessing-LLM-Text-Detection-in-Educational-Contexts` | GEDE (Gehring & Paaßen 2025): essays from BAWE, PERSUADE 2.0 and Annotated Argumentative Essays, with GPT-4o-mini / Llama-3.3 essays, DIPPER paraphrases and "improve-human" rewrites, plus every detector's predictions. The first build read `database/gede_answers.jsonl.gz` and `dataset/mixed_dataset_ids.txt` inside its copy (T [434]). Today's README puts the data and predictions in a SQLite database in `database/`, and `database/gede_answers.jsonl.gz` is not in the repo today (raw.githubusercontent.com 404; `dataset/mixed_dataset_ids.txt` is there), so that file was presumably exported locally; how is not recorded. Training: 205 human / 835 AI. In-dist test: 27 / 359. Unused: 234 / 304, plus 60 mixed. Also the comparison set `gedecmp` (section 4). The AAE human essays are not redistributed. School-essay reference source. | https://github.com/lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts | OK `fc84dfe` | CC BY-NC-SA 4.0 (repo README) | T, R, W |
| `truth-mirror` | HART (Bao et al. 2025): GPT-4o, Claude-3.5-Sonnet, Gemini-1.5-Pro, Qwen2.5-72B and Llama-3.3-70B text on PERSUADE essays, arXiv, stories and news (5 languages), plus an 8k RAID sample and the TOEFL-91 set (T [115]). Train + in-dist test (86 human / 168 AI). | https://github.com/baoguangsheng/truth-mirror | OK `3adce1b` | MIT (repo LICENSE; the catalog row also says "MIT (repo)", T [115]) | T, R, N |
| `ghostbuster-data` | Ghostbuster data: IvyPanda essays, ChatGPT and Claude (T [115]). Training: 454 human / 108 AI. In-dist test: 48 / 17. Unused: 257 / 223. | https://github.com/vivek3141/ghostbuster-data | OK `86ebd72` | CC BY 3.0 (repo LICENSE) | T, R, N |
| `ArguGPT` | 4.5k AI argumentative essays; the human side is not released (T [115]). The repo README today describes a 4k-essay corpus by 7 GPT models plus a 500-essay out-of-distribution set. Train + in-dist test (84 AI). | https://github.com/huhailinguist/ArguGPT (HF mirror `SJTU-CL/ArguGPT`: HF 200) | OK `cfbd00e` | none in the repo; the HF mirror's card says only "cc" | T, R, N |
| `ChatGPT-Detector-Bias` | Liang et al. 2023: TOEFL, Hewlett 8th-grade, college-admission and CS224N texts, with ChatGPT and GPT-4-edited versions, plus 2023 outputs of 7 detectors. Held-out test (300 human / 300 AI; 60 mixed unused). Also comparison set `bias`. Its 88 Hewlett essays are excluded from the ASAP set (T [47]). | https://github.com/weixin-liang/ChatGPT-Detector-Bias (HF mirror `WxWx/ChatGPT-Detector-Bias`: HF 200) | OK `1d05ed8`; `Data_and_Results/{Human,GPT}_Data/*/data.json` present | MIT (README badge) | T, R |
| `human_detectors` | Russell et al. 2025: 300 non-fiction articles (150 human, 150 AI: GPT-4o, Claude, o1-pro, paraphrased, humanized), with expert labels and Pangram / GPTZero / Binoculars outputs. Held-out test (149 human / 150 AI). Also comparison set `humdet`. | https://github.com/jenna-russell/human_detectors | OK `afcf03d` | MIT (repo LICENSE) | T, R |
| `2026-AI-DETECTOR-BENCHMARK` | 1,000 web texts (500 human from the Pile, 500 AI from 13 models), with aggregate results of 4 detectors (run 2026-05-14). Held-out test (500 / 500). Also comparison set `bench2026`, using only the README aggregates at `f802ae0`. The per-item outputs are on Google Drive and were not used. | https://github.com/mattc95/2026-AI-DETECTOR-BENCHMARK | OK `f802ae0` | MIT (repo LICENSE) | T, R |
| `ai-polished-text` | AI-polished human text. Held-out test: 100 human originals (`HWT_original`); the polished rows are presumably the mixed class (not recorded). | https://github.com/ShoumikSaha/ai-polished-text | OK `53b1d26` | none found | R, N |
| `chatgpt-student-essay-study` | 90 essayforum essays with GPT-3.5 / GPT-4 counterparts (T [115]). Held-out test (90 human / 180 AI). | https://github.com/sherbold/chatgpt-student-essay-study | OK `4cef7af` | Apache-2.0 (repo LICENSE) | T, R, N |
| `stylometric-ai-detection` | 2,173 GPT-4o-mini long essays, AI only (T [115]); the repo's human essays (Aeon) are not included. Training pool, role not recorded. | https://github.com/rongzhichen/stylometric-ai-detection | OK `f1135ae` | code MIT; generated essays "released for research use under the same terms" (README) | T, N, W |
| `ArGPT` | Listed among the essay datasets in the catalog bullet (T [115]), with no description. The name matches C4AI's ChatGPT-3.5 argumentation dataset (168 / 172 annotated texts). Training pool, role not recorded. | https://github.com/C4AI/ArGPT | OK `b0ff100` | no licence; README asks for citation | T, N, W |
| `BiScope` | BiScope benchmark data (the catalog's essay bullet mentions its "Essay" subset, T [115]). Training pool, role not recorded. | https://github.com/MarkGHX/BiScope | OK `9e4057d` | CC BY-SA 4.0 (repo LICENSE) | T, N |
| `AdaDetectGPT` | Detector repository with benchmark data. Training pool, role not recorded. | https://github.com/Mamba413/AdaDetectGPT | OK `ff83b52` | none found | N |
| `Binoculars` | Binoculars (Hans et al. 2024) repository and data. Training pool, role not recorded. | https://github.com/ahans30/Binoculars | OK `c8ae2f9` | BSD-3-Clause (repo LICENSE) | N |
| `CHEAT` | CHEAT dataset (ChatGPT-written abstracts). Training pool, role not recorded. | https://github.com/botianzhe/CHEAT | OK `99bdfc2` | MIT (repo LICENSE) | N |
| `CheckGPT` | CheckGPT data (ChatGPT-generated academic writing, per its README). Training pool, role not recorded. The README now points to a newer repo and a Zenodo artifact for the datasets: https://github.com/liuzey/CheckGPT-v2 (OK `7843f67`) and https://zenodo.org/records/11215222 (HTTP 200). | https://github.com/liuzey/CheckGPT | OK `a850036` | none found | N |
| `DALD` | DALD repository and data. Training pool, role not recorded. | https://github.com/cong-zeng/DALD | OK `e221cc5` | none found | N |
| `DNA-GPT` | DNA-GPT repository and data. Training pool, role not recorded. | https://github.com/Xianjun-Yang/DNA-GPT | OK `4130c93` | MIT (repo LICENSE) | N |
| `DetectRL` | DetectRL benchmark. Training pool, role not recorded. | https://github.com/NLP2CT/DetectRL | OK `3472f0a` | none found | N |
| `ImBD` | ImBD repository and data. Training pool, role not recorded. | https://github.com/Jiaqi-Chen-00/ImBD | OK `ef0ad54` | Apache-2.0 (repo LICENSE) | N |
| `LLM-DetectAIve` | LLM-DetectAIve data. Training pool, role not recorded. | https://github.com/mbzuai-nlp/LLM-DetectAIve | OK `e92c588` | none found | N |
| `Lastde_Detector` | Lastde (ICLR 2025) repository and data. Training pool, role not recorded. | https://github.com/TrustMedia-zju/Lastde_Detector | OK `ead6939` | none found | N |
| `M4` | M4 multi-generator, multi-domain benchmark. Training pool, role not recorded. | https://github.com/mbzuai-nlp/M4 | OK `628bf0f` | none found | N |
| `MixSet` | MixSet (mixed human/AI text). Training pool, role not recorded. | https://github.com/Dongping-Chen/MixSet | OK `f37eea5` | none found | N |
| `RaidarLLMDetect` | Raidar repository and data. Training pool, role not recorded. | https://github.com/cvlab-columbia/RaidarLLMDetect | OK `6bd9752` | none found | N |
| `ReMoDetect` | ReMoDetect repository and data. Training pool, role not recorded. | https://github.com/hyunseoklee-ai/ReMoDetect | OK `4b3eb4a` | none found | N |
| `SeqXGPT` | SeqXGPT data. Training pool, role not recorded. A SeqXGPT-style CNN was also tested and not adopted (R). | https://github.com/Jihuai-wpy/SeqXGPT | OK `da2f264` | Apache-2.0 (repo LICENSE) | N |
| `TOCSIN` | TOCSIN repository and data. Training pool, role not recorded. | https://github.com/Shixuan-Ma/TOCSIN | OK `643d99b` | MIT (repo LICENSE) | N |
| `Text-Fluoroscopy` | Text Fluoroscopy repository and data. Training pool, role not recorded. | https://github.com/Fish-and-Sheep/Text-Fluoroscopy | OK `2db37ec` | none found | N |
| `chatgpt-comparison-detection-HC3-Plus` | HC3-Plus. Training pool, role not recorded. | https://github.com/suu990901/chatgpt-comparison-detection-HC3-Plus | OK `6ce4b6a` | none found | N |
| `fast-detect-gpt` | Fast-DetectGPT (Bao et al. 2024) repository and data. Training pool, role not recorded. | https://github.com/baoguangsheng/fast-detect-gpt | OK `971b052` | MIT (repo LICENSE) | N |
| `glimpse` | Glimpse repository and data. Training pool, role not recorded. | https://github.com/baoguangsheng/glimpse | OK `2bf1e72` | MIT (repo LICENSE) | N |
| `jfleg` | JFLEG (learner sentences with fluency corrections). Training pool, role not recorded. | https://github.com/keisks/jfleg | OK `ee06ff8` | CC BY-NC-SA 4.0 (README) | N |

How the essay rows were used, from the recovered README:
- `corpus_essays.jsonl` has 6,031 rows: 3,293 human (DAIGT 1,275, OUTFOX 518, ELLIPSE 1,500) and 2,738 AI (DAIGT 627,
  OUTFOX 1,121, GEDE 990).
- In cross-validation, all school essays form one family.

---

## 3. The 2025-26 frontier collection (`data/raw/frontier/`)

Sub-directories appear to be named `<owner>_<repo>`, but only `frontier/pablocaeg_sloptotal` is recorded literally
(T [806]); the other directory names are not recorded.

The rows were built into `data/processed/frontier_extra.jsonl`:
- Whole sources are held out, except HumanizerBench, which is split by humanizer tool.
- Model A was trained without any of it.
- The file holds many more rows than were used: "439 generators, 26,306 AI rows" (T [981]). Unused rows include
  unscored fiction from EQ-Bench and lechmazur (57-528 rows per flagship model, T [981]; "about 5,600 unused texts
  from current non-Anthropic models", T [973]).

Counts are rows (human / AI) by split, from T [935] and `archive/results/by_test_set.csv`.

| source name in the corpus | what it is / how it was used | canonical URL | check today | licence (as stated) | Ev. |
|---|---|---|---|---|---|
| `frontier:SlopBench` | SlopBench, from the SlopTotal repo's `tests/eval/slopbench/`. Held-out test: 135 human / 296 AI (15 / 4 unused). Also the source of the `slop` evaluation set (section 4) and of SlopTotal's published per-item scores (section 5). | https://github.com/pablocaeg/sloptotal | OK `f5864bc`; pinned `8b9f657` present | MIT (repo LICENSE; model weights keep their own licences) | S, T, R |
| `frontier:EditLens` | Pangram Labs' EditLens release (ICLR 2026). Held-out test: 75 human / 225 AI. Which file the rows came from is not recorded. | https://github.com/pangramlabs/EditLens (HF dataset `pangram/editlens_iclr`: HF 200, gated "auto") | OK `05a588f` | CC BY-NC-SA 4.0 (README) | T, R |
| `frontier:MIRAGE` | MIRAGE benchmark from the DetectAnyLLM repo: human texts from 10 corpora, re-generated, polished and rewritten by 17 LLMs. Held-out test: 120 human / 221 AI. | https://github.com/fjc2005/detectanyllm | OK `ea82e85` | "Pi-Lab License 1.0": non-commercial redistribution and use (LICENSE.txt) | T, R |
| `frontier:yt-script-benchmark` | 20 human YouTube scripts (written in 2023) and 20 matched AI scripts (Claude, GPT, Gemini). Held-out test: 17 human / 20 AI (3 human unused). | https://github.com/hsnmzhrr/ai-detector-benchmark | OK `53233c2` | none found | T, R |
| `frontier:HumanizerBench` | Monthly benchmark of AI humanizer tools. Split by tool on disjoint source texts: raw outputs and 12 tools in training (512 AI rows), seen-tool test rows in-distribution (200), and 5 unseen tools held out (49). | https://github.com/HumanizerBench/humanizerbench (also HF dataset `HumanizerBench/humanizerbench`: HF 200, created 2026-09-20). Which copy was used is not recorded; huggingface.co was blocked in October, so probably GitHub. | OK `ffafef4` | code MIT; cycle data under `data/` CC BY 4.0 (README / LICENSE-data) | T, R, W |
| `frontier:DNA-DetectLLM` | DNA-DetectLLM (NeurIPS 2025) `Data/`: XSum, WritingPrompts and arXiv human texts with GPT-4 Turbo, Gemini-2.0 Flash and Claude-3.7 Sonnet outputs. Training: 158 human / 299 AI (1 unused). | https://github.com/Xiaoweizhu57/DNA-DetectLLM | OK `b387375` | "academic research purposes only" (README) | T, W |
| `frontier:KarrAbstracts` | Abstracts: 159 human / 308 AI, all training. The generator is recorded as "unspecified LLM via OpenRouter (Karr et …" (T [941]). **Source URL UNVERIFIED.** A candidate is arXiv:2608.11256, "Why AI Detection Fails for Academic Integrity" (Karr Jr et al., 2026), whose abstracts were rewritten through OpenRouter. Its arXiv page has no data link, and the match is not confirmed. | UNVERIFIED (paper: https://arxiv.org/abs/2608.11256, HTTP 200) | – | UNVERIFIED | T, W |
| `frontier:AI-Humanizer-dataset` | Humanized AI text: 547 AI rows, all training. **Source URL UNVERIFIED:** web search found no repository of that exact name. | UNVERIFIED | – | UNVERIFIED | T, W |
| `frontier:EQ-Bench-creative` | Creative-writing outputs of current models from EQ-Bench: 152 AI rows in training (28 unused), plus unscored fiction rows. The repository and file are not recorded. The likely source is the Creative Writing Benchmark v3 repo (its README tells readers to read the sample outputs); which file the rows came from is **UNVERIFIED**. | likely https://github.com/EQ-bench/creative-writing-bench | OK `c7c3cee` | none found | T, N |
| `frontier:lechmazur-writing` | LLM Creative Story-Writing Benchmark stories: 248 AI rows in training, plus unscored fiction rows. The local copy was a `.zst` archive (12,255 stories, 47 models, T [973]). The repo's newer `stories_wc/` folder (400 stories per model) was not used. | https://github.com/lechmazur/writing | OK `37b5f00` | none found | T, N |
| `frontier:slop-forensics` | Model outputs from the Slop Forensics toolkit: 163 AI rows in training (5 unused). Which folder was used is not recorded (UNVERIFIED); the README describes generated outputs as `.jsonl` files under `results/datasets/`. | https://github.com/sam-paech/slop-forensics | OK `c313f04` | MIT (repo LICENSE) | T, N |

---

## 4. Evaluation-only document sets (`scripts/eval_docs.py`) and comparison inputs

None of these sets was used for training, except where the table says so. Frozen id lists were in
`data/processed/eval_<set>_ids.json`, which is lost.

| set (`--set`) / `data/raw` dir | what it is / how it was used | canonical URL | check today | licence (as stated) | Ev. |
|---|---|---|---|---|---|
| `asap` / `ASAP-AES` | ASAP-AES (Hewlett 2012), US grades 7-10: 250 essays each from prompt sets 1, 2, 7 and 8, with `@PERSON1`-style tags filled. Liang's 88 Hewlett essays are left out. Scored together with 48 Claude essays written for the same prompts. Evaluation only. | Kaggle https://www.kaggle.com/c/asap-aes (UNVERIFIED from here: kaggle.com answers 404 to curl). **The GitHub copy actually cloned is UNVERIFIED**: `benhamner/ASAP-AES` (OK `11bbb80`) is the competition's metrics repo and holds no essays. Checked alternatives: https://github.com/alex-karev/ASAP (OK `f0e6d64`, cleaned parquet) and https://zenodo.org/records/7641695 (HTTP 200 after a 301 from `/record/7641695`; "Training datasets provided at the ASAP-AES and ASAP-SAS competitions", `essays.xlsx`). | – | UNVERIFIED (Kaggle competition terms) | T [47], R, W |
| `persuade` (from `LLM-AI-Generated-Text-Detection`) | 1,000 PERSUADE 2.0 essays, grades 6-12, from the DAIGT copy (`source == persuade_corpus`). They are essays no row of the essay datasets comes from: fewer than 3 shared 8-word shingles with the DAIGT / OUTFOX / ELLIPSE / GEDE / chatgpt-student-essay-study rows. Evaluation only. A later scan against every corpus row (S; T [115], [397]) found 21 essays sharing ≥3 shingles with some row, 10 of them with training rows (truth-mirror; 3-11 shared phrases, quotations of the prompts' source article or stock phrases), and 1 essay that is also a HART test row. | Canonical corpus: https://github.com/scrosseye/persuade_corpus_2.0 (the CSVs are on Google Drive, linked from its README; preprint https://zenodo.org/records/8221504, HTTP 200) | OK `5bdbad1` | CC BY 4.0 (corpus README). The flagged repo's README lists PERSUADE 2.0 as CC BY-NC-SA 4.0; the corpus's own README is the primary statement. | S, T [47], R |
| `ellipse` (`ELLIPSE-Corpus` + `ELLIPSE-extra`) | 600 ELLIPSE essays (English learners, grades 8-12) not in any corpus row, from the train file plus the test file (`load_ellipse_test()`). Evaluation only. The later scan found 6 of them sharing text with mixed (Claude-polished, evaluation-only) rows and none with training rows (S; T [115]). **What `ELLIPSE-extra` held is not recorded**; it may be the extracted test or raw-ratings zip of the same repo (UNVERIFIED). | https://github.com/scrosseye/ELLIPSE-Corpus (preprint https://zenodo.org/records/11217937, HTTP 200) | OK `710963b` | CC BY 4.0 (README) | T [47], R |
| `kaggle` / `AI-Detection-Student-Writing` | The test essays released by the organisers of the Kaggle "LLM - Detect AI Generated Text" competition (the repo README names the data file `ai_detect_essays_filtered.csv`; the transcript does not name the file). All 2,209 released AI essays (PaLM 2, Gemini 1.0, GPT-4, written few-shot) and 1,500 of the 5,733 human essays (crc32 order). A corpus row with ≥50% of its shingles inside an essay excluded that essay. Evaluation only. | https://github.com/scrosseye/AI-Detection-Student-Writing (competition page https://www.kaggle.com/competitions/llm-detect-ai-generated-text, linked from the repo README; UNVERIFIED from here) | OK `c56894d` (pinned) | CC BY-NC-SA 4.0 (README) | S, T [737], R |
| `slop` (frontier `pablocaeg_sloptotal`) | 811 SlopBench essay items: the copies of Liang's TOEFL, 8th-grade and college essays (249 human), 249 counterparts by six 2026 models written on 2026-10-01, and essay hard cases. Polished and continued items are label −1. Evaluation and comparison. | https://github.com/pablocaeg/sloptotal (`tests/eval/slopbench/`) | OK; pinned `8b9f657` present | MIT | S, T [806], R |
| `flagged_ellipse` / `flagged` | Per-essay scores of nine open detectors on ELLIPSE's train file ("Fixed by AI, Flagged as AI", 2026). Joined to the 305 evaluation essays that come from that file. Comparison only. The repo does not redistribute the essays. | https://github.com/Dek0rta/flagged (DOI 10.5281/zenodo.23400778 in its README) | OK `be26fd3` (pinned) | code MIT (LICENSE); essays keep their upstream licences | S, T, R |
| `toefl_pangram` / `EditLens-nonnative` | A CSV from the EditLens release with Pangram v3.2 scores on Liang's 91 TOEFL essays (texts verified identical). Comparison only. The file name is not in the transcript (the summary says only "the EditLens CSV"); the likely file is `data/nonnative_english.csv`, which exists at the pinned commit and has a `pangram_v3.2_score` column. | https://github.com/pangramlabs/EditLens | OK `05a588f` (pinned) | CC BY-NC-SA 4.0 | S, T [825], R |
| `gedecmp` (from GEDE) | The GEDE comparison set. Answers to questions that any training row comes from (359) are dropped, and the AAE human essays (19) are not redistributed. That leaves BAWE: 16 human vs 32 AI essays. In-distribution for us. | (GEDE repo, section 2) | OK `fc84dfe` | CC BY-NC-SA 4.0 | T, R |
| `bias`, `humdet`, `bench2026` | Liang et al., Russell et al. and the 2026 benchmark, scored whole (section 2). | (section 2) | OK | (section 2) | T, R |
| `textbook` | 79 OpenStax textbook sections from before 2022-11 (edited human prose), 8 sections from each of 10 books (7 from Introduction to Philosophy). Ids are `openstax:<book>:<module>`; module `m45429` is confirmed in `osbooks-biology-bundle`. Built by `scripts/build_textbook_eval.py` (lost); the git-dated commit used is not recorded. Evaluation only. | https://github.com/openstax/osbooks-biology-bundle, `-chemistry-bundle`, `-college-physics-bundle`, `-introduction-sociology`, `-microbiology`, `-principles-economics-bundle`, `-psychology`, `-us-history`, `-writing-guide`, `-introduction-philosophy` (all `https://github.com/openstax/osbooks-<book>`) | all 10 OK | CC BY-NC-SA 4.0 (LICENSE file of each repo at HEAD) | R (`docs_textbook.csv`), N |
| `ib` (`ib`, `ib2`) | 118 pre-ChatGPT and 32 post-2022 public IB IAs, EEs and TOK essays found on GitHub. Evaluation only. **Deliberately not listed** (section 9). | – | – | – | S, R |
| `fullia` | 39 complete AI-written IB documents by four Claude models. Generated in the project (section 8). | – | – | – | S, R |
| `fewshot` / `fewshot_gen` | 185 accepted essays by four local models continuing three PERSUADE essays. Evaluation; a training experiment with them was not adopted. Generated in the project (section 8). | – | – | – | S, T |
| own texts / famous texts | 34 texts Claude wrote for the test, and 6 famous public-domain human texts: an opening and a middle passage each of *Pride and Prejudice*, *A Tale of Two Cities* and Federalist No. 10 (file names `pride_prejudice_*`, `tale_two_cities_*`, `federalist10_*` in `archive/results/own_texts.csv`). Evaluation only. **The edition or download source of the famous texts is not recorded** (Project Gutenberg answered 503 "down for maintenance" on 2026-11-30, so no candidate URL was checked). | – | – | – | S, T [233], R |

---

## 5. Published outputs of other detectors used in the comparison

The same-item comparison (`scripts/bench_compare.py`, `docs/COMPARISON.md`) used no downloads beyond the
repositories above:

| detectors | where their outputs come from |
|---|---|
| GPTZero, Originality.ai, ZeroGPT, Sapling, Crossplag, Quill.org, OpenAI/RoBERTa (2023 runs) | `ChatGPT-Detector-Bias` |
| Pangram v3.2 on the TOEFL essays | an EditLens CSV (probably `data/nonnative_english.csv`; see section 4) |
| Pangram, GPTZero, Binoculars (January 2025), expert majority | `human_detectors` |
| SlopTotal (calibrated and pre-calibration) and its 23 engines | `sloptotal` `tests/eval/slopbench/*.jsonl` (sha256 keys checked) |
| GPTHumanizer, GPTZero, ZeroGPT, Sapling (aggregates only) | 2026 benchmark README at `f802ae0` |
| GPTZero, Ghostbuster, Fast-DetectGPT, DetectGPT, RoBERTa, intrinsic-dim | GEDE database |
| nine open detectors on ELLIPSE | `flagged` `results/scores*/` |

---

## 6. Baseline detectors run in the first build (comparison only)

Both were loaded "without executing any downloaded code" by `scripts/run_baselines.py`, after
`scripts/fetch_baselines.py` put them in `models/baselines` (T [775]).
- Both scripts are lost.
- How the weights were fetched while huggingface.co was blocked is not recorded.
- huggingface.co is reachable now (T [977], and the check below).

| detector | what it is / settings used | canonical URL | check today | licence | Ev. |
|---|---|---|---|---|---|
| Desklib AI Text Detector v1.01 | DeBERTa-v3-large with attention-masked mean pooling and one linear unit. P(AI) = sigmoid on the first 768 tokens, threshold 0.5. The first build noted 94.87% of AI texts detected at 5% FPR on the RAID leaderboard (non-adversarial), and that the model card names RAID as its dataset without further detail on training data (T [775], [806]). | https://huggingface.co/desklib/ai-text-detector-v1.01 | HF 200, revision `5fdea974cd42` (2025-02-17) | MIT (model card) | S, T [775] |
| OpenAI RoBERTa GPT-2 output detector | OpenAI's 2019 detector, RoBERTa-base Hugging Face port. P(AI) = softmax index 0 ("fake") on the first 510 tokens, threshold 0.5. | https://huggingface.co/openai-community/roberta-base-openai-detector (original code: https://github.com/openai/gpt-2-output-dataset, `detector/`) | HF 200, revision `6cba99c003b7`; GitHub OK `b76f67c` | MIT (model card) | S, T [775] |

---

## 7. Language models

| model | how it was used | where the first build got it | canonical URL / check today | licence | Ev. |
|---|---|---|---|---|---|
| Qwen3-0.6B | "Observer" of the PairScorer: per-token statistics and hidden states for every chunk; the assistant-context pass; the tokenizer in `build_gen_corpus.py`. | `models/qwen3-0.6b`, pulled from Docker Hub's `ai/qwen3` OCI artefacts with `scripts/oci_pull.py` (lost), because huggingface.co was blocked. **The tag is not recorded**; Docker Hub lists `0.6b-safetensors` among others today. | https://huggingface.co/Qwen/Qwen3-0.6B: HF 200, revision `c1899de289a0`; Docker Hub `ai/qwen3`: 200 | Apache-2.0 | S, T [163], [173], R |
| Qwen3-1.7B | "Performer" of the PairScorer. | `models/qwen3-1.7b`, from Docker Hub `ai/qwen3`; tag not recorded (`1.7b-safetensors` exists today) | https://huggingface.co/Qwen/Qwen3-1.7B: HF 200, revision `70d244cc86cc` | Apache-2.0 | S, T [163], R |
| Llama 3.2 3B Instruct (GGUF Q4_K_M) | Few-shot student-essay generator (`gen_fewshot.py`, raw `/completion` through llama.cpp `llama-server`). | `models/gen-llama3.2-3b/model.gguf` from `ai/llama3.2:3B-Q4_K_M` (config digest `sha256:3c0bb09bb8fd…`, T [812]); GGUF name "Llama 3.2 3B Instruct" (T [819]) | Docker Hub tag `3B-Q4_K_M` listed today; https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct: HF 200 (gated) | Llama 3.2 Community License (HF card); a LICENSE file shipped with the artefact | T |
| Granite 4.1 3B (GGUF Q4_K_M) | Few-shot generator. | `models/gen-granite4.1-3b/granite-4.1-3b-Q4_K_M.gguf` from `ai/granite4.1:3b-q4_K_M` (config digest `sha256:733ed0c784e5…`); GGUF name "Granite-4.1-3B" | Docker Hub tag `3b-q4_K_M` listed; https://huggingface.co/ibm-granite/granite-4.1-3b: HF 200 | Apache-2.0 (HF card) | T [812], [819] |
| SmolLM3 3B (GGUF) | Few-shot generator. | `models/gen-smollm3/model.gguf` (GGUF size label 3.1B). **The Docker reference was cut off in the transcript output** (UNVERIFIED); Docker Hub `ai/smollm3` has tags `F16`, `Q4_K_M`, `Q8_0`. | Docker Hub `ai/smollm3`: 200; https://huggingface.co/HuggingFaceTB/SmolLM3-3B: HF 200 | Apache-2.0 (HF card) | T [812], [819] |
| Qwen3.5 4B (GGUF Q4_K_M) | Few-shot generator. | `models/gen-qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf` from `ai/qwen3.5:4b-q4_K_M` | Docker Hub tag `4b-q4_K_M` listed; https://huggingface.co/Qwen/Qwen3.5-4B: HF 200 | Apache-2.0 (HF card) | T [812], [819] |
| Gemma 4 E2B (GGUF Q4_K_M) | Downloaded (`ai/gemma4:e2b-q4_K_M`, config digest `sha256:e562235af4cc…`) and later deleted (`REMOVED.txt`). What it was used for is not recorded. | `models/gen-gemma4-e2b` | Docker Hub tag `e2b-q4_K_M` listed; https://huggingface.co/google/gemma-4-E2B: HF 200 | Apache-2.0 (HF card) | T [812] |
| llama.cpp (`llama-server`) | Runtime for the GGUF generators (`/opt/llama.cpp/build/bin/llama-server`). The version is not recorded. | – | https://github.com/ggml-org/llama.cpp: OK `9a278b0` | MIT | T [22], [280] |

The generators of `data/raw/local_gen` (an earlier local-generation batch) are not recorded.

---

## 8. Text generated in the project (cannot be re-downloaded)

These were lost with the machine. The new repo's `.gitignore` keeps `data/raw/claude_gen/` and `data/raw/generated/` in
git so that this cannot happen again.

| directory | what it held |
|---|---|
| `data/raw/claude_gen/` | Documents by Claude Opus / Sonnet / Haiku 5.5 and Fable 5.1, in batches such as `r2_*` … `r14_*` plus named batches (e.g. `opus_toklit`, `haiku_general`). They cover IB coursework, university, web and general genres, school essays (rounds 13-14, including the 48 ASAP-prompt essays) and the 39 `fullia` IB documents, plus paraphrase attacks and 24 Claude-polished human texts. Whole batches were held out (R). |
| `data/raw/claude_gen_inputs/` | Inputs for those batches; contents not recorded. |
| `data/raw/local_gen/` | An earlier batch from local models; models and contents not recorded. |
| `data/raw/fewshot_gen/` | 200 few-shot essays (50 per model, 185 accepted) with `meta` and `server.log` files (T [22], [862], [898]). |
| `results/redteam/` | Evasion texts written by Claude agents under 10 strategies (R). |

---

## 9. Anonymised sources (not listed on purpose)

These are documents by private individuals (students). Following `CLAUDE.md`, they are referred to only as e.g.
"IB document 001", never by author or repository name, so no URLs are given here.

| directory | what it held |
|---|---|
| `data/raw/ib`, `data/raw/ib2` | Public IB IAs, EEs and TOK essays on GitHub: 107 + 43 documents, with git-date evidence for the pre-ChatGPT ones. Evaluation only. |
| `data/raw/student_academic`, `student_academic2` | Pre-ChatGPT student writing from git-dated repositories: school reports, NEA write-ups, lab reports, ESL writing. These are the human training class's hardest negatives, held out as one family for thresholds. |

The source lists `docs/ib_sources.md` and `docs/student_academic_sources.md` are lost. The transcript keeps only the
method (T [125]): GitHub repository search pages, used only to get repository names, restricted with
`pushed:<2022-11-30`. IB queries looked like `"extended essay"` and `IB language:TeX IA`; student-writing queries
looked like `"lab report" language:TeX`. Rebuilding these sets means searching again and anonymising again.

---

## 10. Tried or considered, not used

| source | what happened | URL / check today | Ev. |
|---|---|---|---|
| PELIC (Pittsburgh English Language Institute Corpus, learner writing 2005-2012) | Cloned at `c4526ba`. The text files are Git LFS objects, and the proxy's anonymous lane served no LFS (the `media.githubusercontent.com` LFS URLs also returned 403); the Zenodo record was blocked at the time. Dropped. | https://github.com/ELI-Data-Mining-Group/PELIC-dataset (OK `c4526ba`; `git lfs pull` needed); https://zenodo.org/records/3991977 (HTTP 200 now); https://media.githubusercontent.com/media/ELI-Data-Mining-Group/PELIC-dataset/master/corpus_files/question.csv (HTTP 200 now) | T [352], [358], [364], [368], [379], [397] |
| W&I+LOCNESS (BEA-2019) | The hosts were blocked (403) on 2026-10-28. Not used. | https://www.cl.cam.ac.uk/research/nl/bea2019st/ and the archive https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz (both HTTP 200 now); https://ilexir.co.uk/datasets/index.html (also tried, HTTP 200 now) | T [341], [342] |
| RAID benchmark / leaderboard | Used only through HART's RAID sample. `scripts/raid_predict.py` was ready, but submitting to the leaderboard is a public pull request and was left to the user. | https://github.com/liamdugan/raid (OK `84c2ea4`, MIT); HF dataset `liamdugan/raid` (HF 200, MIT) | S, T [977] |
| M4GT-Bench, mild-rgb ELI5/AITA (2,900 AI texts from seven 2026 models), textsightai, HumanizerBench's November cycle, lechmazur `stories_wc/` | Named by the 2026-11-07 audit as new data worth adding; not downloaded. **URLs not recorded (UNVERIFIED)**, except lechmazur (section 3) and HumanizerBench (section 3). | – | T [973] |

---

## 11. Licence notes

**Stated in the transcript:**
- PELIC: CC BY-NC-ND 4.0, "permits non-commercial evaluation use" (T [358], [362]).
- HART / truth-mirror: "MIT (repo)" (T [115]).

**Stated by the sources today** (README or LICENSE read on 2026-11-30):
- **Non-commercial:**
  - CC BY-NC-SA 4.0: the Kaggle test essays (scrosseye), GEDE, EditLens, JFLEG, and the OpenStax book repos.
  - Pi-Lab non-commercial licence: MIRAGE / DetectAnyLLM.
  - "Academic research purposes only": DNA-DetectLLM.
- **PERSUADE 2.0 and ELLIPSE:** CC BY 4.0, according to their own READMEs. The flagged repo's README calls both
  CC BY-NC-SA 4.0; the primary READMEs take precedence, but check before any commercial use.
- **ASAP-AES and DAIGT v2:** Kaggle terms, not checked here (UNVERIFIED).
- **A LICENSE file in a code repository** (MIT, Apache-2.0, BSD) may cover only the code, not the text data it ships.
  Check the dataset's own terms before redistributing any of it.
- **Practical rule for this repository:** keep every raw dataset out of git (as `.gitignore` already does). Record URL,
  commit and licence in `data/raw/_provenance.tsv` as you re-download, and never redistribute essays from these
  corpora.

---

## 12. What is missing or unverified

- **The versions of every source except the five pinned commits in section 1.** `_provenance.tsv` is lost, so the
  re-download will be today's HEAD, not the first build's commit.
- **Repository identity is inferred from the directory name** (evidence code N) for most of section 2 and for
  EQ-Bench, lechmazur and slop-forensics.
- **Sources with no known URL:**
  - `frontier:KarrAbstracts` and `frontier:AI-Humanizer-dataset`: no source found.
  - `ASAP-AES`: which GitHub copy was cloned.
  - `ELLIPSE-extra`: contents.
  - The edition or download source of the 6 famous public-domain texts (their titles are known, section 4).
  - The exact EditLens CSV used for Pangram v3.2 (probably `data/nonnative_english.csv`), and how the first build
    produced `database/gede_answers.jsonl.gz` from the GEDE repo.
  - The folders of EQ-Bench and slop-forensics that the frontier rows came from.
  - The `local_gen` models.
  - The SmolLM3 Docker tag.
  - The Qwen3 Docker tags.
  - How the baseline detectors were fetched.
- **Kaggle pages** (ASAP-AES, the LLM-Detect competition, DAIGT v2) could not be checked from this machine.
- **The roles of 24 training-pool datasets** (train vs unused rows) are not recorded.
- **Generated and anonymised data** (sections 8-9) cannot be recovered by download.

# Recovered source code of the lost AI-text detector: index

The detector lived in `/home/user/ai-detector` on a cloud machine that was deleted before anything was pushed. This folder holds what the surviving conversation record shows of its source files: the transcript dump (every message, tool call and tool result from 2026-10-28 12:47 UTC on) and the summary written when the conversation was compacted that day. Nothing here was written from memory or filled in: a line is here only if the transcript prints it, or an edit recorded in the transcript wrote it.

Files listed: 74, in 72 rows (one row covers extract_rt2.sh, extract_r11.sh and extract_phase6.sh). Complete: 3 (plus 2 documents recovered by a separate step). Fragments: 29. Name only: 40 files (38 rows).

## Status

* **complete**: the whole file is known. The latest version is in this folder under the same relative path, exactly as reconstructed (no header added).
* **complete\***: recovered by another step of this rebuild into `archive/docs/`; not repeated or re-checked here.
* **fragments**: only parts are known. `<path>.fragments.md` holds each part with its line range and the transcript record index `[N]` (the `===== [N]` headers of the dump), in file order, marks every missing range, lists the edits that were applied, and quotes what the summary says about the file.
* **name only**: the file is mentioned (run, imported or described), but none of its lines appears.

## How the files were rebuilt

* Starting point: the most complete printout of each file (`cat`, `sed -n a,bp`, `head`, `grep -n` with or without context). Overlapping printouts were checked against each other line by line; none disagreed.
* Every later change recorded in the transcript was replayed in order on the known text: Edit tool calls (old/new strings), the Python replace scripts (`s.replace(old, new)`, with their assertions), and `sed -i` (none touched code). Fragments printed before an edit are shown renumbered and with the edit applied.
* Checks: `scripts/run_fewshot_exp.sh` after its three Edits matches the `sed -n 18,50p` printout taken after them ([628]). Printouts taken after an edit confirm the renumbering for these edits: exp_essay_weight.py and exp_fewshot.py at [489] (`grep -n` after the replace); eval_docs.py at [144] (`sed -n 143,150p` after the replace, then [726], [730], [736]); bench_compare.py at [139]/[144] ([151], [801], [805], [824]). No printout follows these edits, so the line numbers after them are computed from the edit alone: build_essays.py [450], eval_docs.py [740], bench_compare.py [833], tests/test_essays.py [880], and exp_fewshot.py [784] (where the position of the edit is itself an assumption, see its fragments file).
* The tool output trims leading and trailing blank lines. Where a printout's line count shows that a blank line was trimmed (anchored by `grep -n` line numbers), the fragments file says so; only such inferred blank lines were added.
* Lines cut by `cut -c1-N` in a printout are marked as cut (only some documentation lines were).
* `README.md` and `docs/COMPARISON.md` were printed in full ([64], [70]; [91], [92], [98]) and are recovered in `archive/docs/` by a separate step.

## Files

| path | purpose (as stated in the transcript or summary) | status | recovered as |
|---|---|---|---|
| `.gitignore` | Ignore rules for large or regenerable artefacts (`data/raw/*`, `models/`, `results/feats/`, `bundle/` ...), keeping the Claude-written documents and the few-shot generations (its own comments) | fragments | [`.gitignore.fragments.md`](.gitignore.fragments.md) (17 lines) |
| `README.md` | Project README: results at a glance, school essays, comparison with other detectors, usage, reproduce steps, data, limitations (summary; cat -n at [64], [70]) | complete* | `archive/docs/README_final.md` (separate step) |
| `bench_score_all.sh` | Called by final_run2.sh ('the evaluations of eval_bundle.sh and bench_score_all.sh'); 'scores only bias, humdet, gedecmp, asap, bench2026, persuade and ellipse' (README; verification finding). Directory not printed | name only | - |
| `detector/api.py` | Production API: `analyze(text, sentences=True, explain=False, profile=None)`, `verdict(logit, profile)`; provides `AIDetector` and `chunk_text` (summary; imports) | name only | - |
| `detector/chunking.py` | `ProseView`; chunks are 'cut exactly as at inference (ProseView + chunk_text)' (build_extra_chunks.py docstring) | name only | - |
| `detector/cli.py` | Command-line interface: `--profile` with help text, `ap.error` on an unknown profile, prints the profile (summary) | name only | - |
| `detector/model.py` | Model code: `threshold_at_fpr`, `pick_thresholds`, `Calibrated` (Platt scaling), `SCHEMA_VERSION`, `MODERN_SOURCES`, `set_calibration(..., profiles=None)`, `thresholds_for` (printout; summary) | fragments | [`detector/model.py.fragments.md`](detector/model.py.fragments.md) (37 lines; 1 block(s) of unknown position) |
| `detector/normalize.py` | `normalize` (imported by build_extra_chunks.py) | name only | - |
| `detector/prose.py` | `is_prose` (imported by build_gen_corpus.py, build_extra_chunks.py) | name only | - |
| `detector/server.py` | Web server: request field `profile: str \| None = None`; inside the lock `det = detector()`; ValueError -> 400, other errors -> 500 JSON (summary) | name only | - |
| `detector/static/index.html` | Web page: 'Writing type' select (`id="profile"`), sends `{text, profile}`, scope note (summary) | name only | [`detector/static/index.html.fragments.md`](detector/static/index.html.fragments.md) (summary's description only) |
| `docs/COMPARISON.md` | 'Same-item comparison with other detectors', generated by `scripts/bench_compare.py` (sed at [91], [92], [98]) | complete* | `archive/docs/COMPARISON_final2.md` (separate step) |
| `docs/ESSAYS.md` | 'school essays by population': results for 13 human and 18 AI essay populations (README) | name only | - |
| `docs/RESULTS.md` | Results, 'generated by `scripts/make_results.py` after training' (README) | name only | - |
| `docs/dashboard/index.html` | The repository's dashboard page (tiles and sections, incl. 'School essays: whole essays never used for training') (grep lines; summary) | fragments | [`docs/dashboard/index.html.fragments.md`](docs/dashboard/index.html.fragments.md) (4 lines) |
| `docs/datasets_catalog.md` | Catalogue of the datasets (table rows and per-dataset notes, e.g. truth-mirror / HART) (grep at [114]) | fragments | [`docs/datasets_catalog.md.fragments.md`](docs/datasets_catalog.md.fragments.md) (3 lines) |
| `docs/ib_sources.md` | Where the public IB documents came from (search queries) (grep at [124]) | fragments | [`docs/ib_sources.md.fragments.md`](docs/ib_sources.md.fragments.md) (1 line) |
| `docs/research_survey.md` | 'Literature survey' (README) | fragments | [`docs/research_survey.md.fragments.md`](docs/research_survey.md.fragments.md) (2 lines) |
| `docs/student_academic_sources.md` | Where the pre-ChatGPT student academic writing came from (GitHub searches restricted to `pushed:<2022-11-30`) (grep at [124]) | fragments | [`docs/student_academic_sources.md.fragments.md`](docs/student_academic_sources.md.fragments.md) (1 line) |
| `exp_seq.py` | Optional extra feature 'seq' (token-sequence CNN) (train.py comment). Directory not printed | name only | - |
| `extract_rt2.sh, extract_r11.sh, extract_phase6.sh` | PairScorer features of later corpora (README). Directory not printed | name only | - |
| `gen_loader.py` | `load_generated()`, `claude_model` (imports). Directory not printed (scripts import it with `scripts/` on sys.path) | name only | - |
| `interim_train.py` | Dumps 'the top-60 held-out false positives and misses' (overfit-audit result at [972]). Directory not printed | name only | - |
| `make_splices.py` | Builds the splice evaluation set, 'evaluation only' (build_essays.py comment). Directory not printed | name only | - |
| `raw_dataset_loaders.py` | Raw dataset loaders: `LOADERS`, `load_asap`, `asap_key`, `load_ellipse_test`, `_p` (imports). Directory not printed | name only | - |
| `scripts/add_profiles.py` | 'adds profiles post hoc; verifies the default thresholds reproduce' / 'profile for older bundles' (summary; README) | name only | - |
| `scripts/audit_overlap.py` | 'mislabelled rows, document-level train/test overlap -> audit.json' (README) | name only | - |
| `scripts/bench_compare.py` | Same-item comparison with other detectors -> `docs/COMPARISON.md` and `results/bench/comparison_<tag>.json` (README; its code) | fragments | [`scripts/bench_compare.py.fragments.md`](scripts/bench_compare.py.fragments.md) (444 of 909 lines) |
| `scripts/build_corpus.py` | 'unify ~36 datasets + generated text (dedup, caps, splits)'; supplies `MAX_TOKENS`, `MIN_WORDS`, `dedup_key`, `gen_split`, `h`, `TEST_BATCHES` (README; imports) | fragments | [`scripts/build_corpus.py.fragments.md`](scripts/build_corpus.py.fragments.md) (1 line) |
| `scripts/build_essays.py` | 'PERSUADE / ELLIPSE / DAIGT / OUTFOX / GEDE essays -> corpus_essays.jsonl'; `shingles`, `Index`, `fill_placeholders` (README; code) | fragments | [`scripts/build_essays.py.fragments.md`](scripts/build_essays.py.fragments.md) (125 lines) |
| `scripts/build_extra_chunks.py` | 'More chunks per modern-AI document' (Claude-written and red-team documents) -> corpus_extra*.jsonl (docstring) | fragments | [`scripts/build_extra_chunks.py.fragments.md`](scripts/build_extra_chunks.py.fragments.md) (36 lines) |
| `scripts/build_fewshot_corpus.py` | corpus_fewshot.jsonl (training; drops chunks sharing >=10 shingles with human training rows) and corpus_kaggle_eval.jsonl (<=120 per generator, 500 human) (summary) | name only | - |
| `scripts/build_frontier_corpus.py` | '2025-26 frontier models -> corpus_phase2.jsonl' (README) | name only | - |
| `scripts/build_gen_corpus.py` | 'Supplementary corpus from generated documents that are not yet in an existing corpus file' (docstring) | fragments | [`scripts/build_gen_corpus.py.fragments.md`](scripts/build_gen_corpus.py.fragments.md) (40 lines) |
| `scripts/build_phase5.py` | 'error-analysis data: news/typographic humans, typography' (README) | name only | - |
| `scripts/build_phase6.py` | '4 more humanizer tools (non-test sources) -> corpus_humanizer2.jsonl' (README) | name only | - |
| `scripts/build_redteam_corpus.py` | 'red-team evasion texts -> corpus_redteam.jsonl' (README) | fragments | [`scripts/build_redteam_corpus.py.fragments.md`](scripts/build_redteam_corpus.py.fragments.md) (1 line) |
| `scripts/build_student_academic.py` | 'pre-ChatGPT student writing (git-dated repositories)' (README) | name only | - |
| `scripts/build_textbook_eval.py` | Builds the `textbook` evaluation set of eval_docs.py (eval_docs.py comment) | name only | - |
| `scripts/clean_corpus.py` | Removes 'dataset artefacts' (corpus_v1 -> corpus_v2); `clean` (README; imports) | name only | - |
| `scripts/essay_report.py` | Essay report over model reports (`--reports ...`); defines the human and AI essay populations `HUMAN`, `AI` (README; exp_essay_weight.py) | name only | - |
| `scripts/eval_baselines.py` | Baselines on the same rows -> results/reports/baselines.json (final_run.sh) | name only | - |
| `scripts/eval_bundle.sh` | 'own/famous samples, red-team rounds, and eval_docs.py on the textbook, complete AI-written IB and public IB document sets' (README) | name only | - |
| `scripts/eval_docs.py` | Whole-document evaluation sets (`load_set`) and their cached verdicts in results/docs_eval/<set>__<bundle>.json (code; README) | fragments | [`scripts/eval_docs.py.fragments.md`](scripts/eval_docs.py.fragments.md) (187 of 302 lines) |
| `scripts/exp_essay_weight.py` | 'Does giving school essays more weight in training improve how the detector ranks essays?' (tested, not adopted) (docstring) | fragments | [`scripts/exp_essay_weight.py.fragments.md`](scripts/exp_essay_weight.py.fragments.md) (137 of 140 lines) |
| `scripts/exp_fewshot.py` | Few-shot training experiment, variants base / fewshot, run twice (not adopted) (summary; docstring fragment) | fragments | [`scripts/exp_fewshot.py.fragments.md`](scripts/exp_fewshot.py.fragments.md) (4 lines; 1 block(s) of unknown position) |
| `scripts/exp_generalize.py` | Generalisation experiments -> results/reports/experiments.json (final_run.sh) | name only | - |
| `scripts/export_dashboard.py` | 'CSV tables for the dashboard'; `export_comparison(tag)` writes essay_sets.csv, comparison.csv, kaggle_generators.csv (README; summary) | fragments | [`scripts/export_dashboard.py.fragments.md`](scripts/export_dashboard.py.fragments.md) (5 lines) |
| `scripts/extract.py` | PairScorer feature extraction; 'Resumable: results are appended to a .pkl.part stream and skipped on restart' (its line 3) | fragments | [`scripts/extract.py.fragments.md`](scripts/extract.py.fragments.md) (9 lines) |
| `scripts/extract_assistant.py` | 'assistant-context features'; shards, `--merge`, `--also-done`; `records` (README; its options) | fragments | [`scripts/extract_assistant.py.fragments.md`](scripts/extract_assistant.py.fragments.md) (11 lines) |
| `scripts/extract_essays.sh` | 'PairScorer features for the school-essay corpus (corpus_essays.jsonl, scripts/build_essays.py)' (its header) | complete | [`scripts/extract_essays.sh`](scripts/extract_essays.sh) (12 lines) |
| `scripts/fetch_baselines.py` | Fetches the open baseline detectors ('Detectors (fetched by scripts/fetch_baselines.py; loaded without executing any downloaded code)') (run_baselines.py docstring) | name only | - |
| `scripts/final_run.sh` | 'Final run, after feature extraction has finished': assistant-store merge, audit, models A and B, evaluations, baselines, experiments, RESULTS.md and dashboard tables (its header); it writes `assistant__qwen3-0.6b.final.pkl` (its lines 11-15), which final_run2.sh reuses. Which bundle it last produced is not stated | fragments | [`scripts/final_run.sh.fragments.md`](scripts/final_run.sh.fragments.md) (47 lines) |
| `scripts/final_run2.sh` | 'School-essay round (October 2026)' pipeline: features, audit, models A and B, every evaluation, reports (its header) | fragments | [`scripts/final_run2.sh.fragments.md`](scripts/final_run2.sh.fragments.md) (30 lines) |
| `scripts/final_train.py` | 'models A (no frontier) and B'; `CORPORA`, `feature_files()` (README; code) | fragments | [`scripts/final_train.py.fragments.md`](scripts/final_train.py.fragments.md) (13 lines) |
| `scripts/fix_chunks.py` | corpus_v2 -> corpus_v3 and corpus_phase2 -> corpus_phase3 (README reproduce lines; purpose not stated further) | name only | - |
| `scripts/fix_html_rows.py` | 'rows with <br>/<p>/&nbsp; rebuilt as inference sees them (id '<id>:h')' (README) | name only | - |
| `scripts/gen_fewshot.py` | Few-shot student imitations from local GGUF models via llama-server raw /completion (summary; runner scripts) | fragments | [`scripts/gen_fewshot.py.fragments.md`](scripts/gen_fewshot.py.fragments.md) (3 lines from a traceback) |
| `scripts/ib_write_sources_doc.py` | Not stated (one line of it, about WebFetch/WebSearch output, was printed) | fragments | [`scripts/ib_write_sources_doc.py.fragments.md`](scripts/ib_write_sources_doc.py.fragments.md) (1 line) |
| `scripts/make_results.py` | Writes docs/RESULTS.md from a training report (`--report ... --bundle-tag ... --scores-tag ...`); `load_rows` (README; imports) | name only | - |
| `scripts/oci_pull.py` | Pulls the `ai/qwen3` OCI artifacts 'because huggingface.co is not reachable here' (README) | name only | - |
| `scripts/pipeline9.sh` | 'PairScorer features (resumable, sharded; earlier stages: pipeline6-8; later corpora: extract_rt2.sh, extract_r11.sh, extract_phase6.sh and extract.py on corpus_html_fix.jsonl)' (README, a comment over two lines; the earlier stages' file names are not printed) | name only | - |
| `scripts/raid_predict.py` | RAID leaderboard predictions, 'ready and tested'; the submission is left to the repository owner (README) | name only | - |
| `scripts/resume_fewshot_gen.sh` | Resumes few-shot generation runs with fewer than 50 files after run_fewshot_gen.sh (pid $1) ends (its header) | complete | [`scripts/resume_fewshot_gen.sh`](scripts/resume_fewshot_gen.sh) (20 lines) |
| `scripts/run_baselines.py` | 'Run open detectors on the same documents as our evaluation sets' (Desklib v1.01, OpenAI RoBERTa) (docstring) | fragments | [`scripts/run_baselines.py.fragments.md`](scripts/run_baselines.py.fragments.md) (36 lines) |
| `scripts/run_fewshot_exp.sh` | Few-shot experiment chain: corpora -> PairScorer and assistant features -> exp_fewshot.py twice (its header) | complete | [`scripts/run_fewshot_exp.sh`](scripts/run_fewshot_exp.sh) (47 lines) |
| `scripts/run_fewshot_gen.sh` | 'Few-shot student-imitation essays from the four local GGUF models in turn' (its header) | fragments | [`scripts/run_fewshot_gen.sh.fragments.md`](scripts/run_fewshot_gen.sh.fragments.md) (12 lines) |
| `scripts/sa_write_sources_doc.py` | Not stated (one line of it, about the GitHub search terms, was printed) | fragments | [`scripts/sa_write_sources_doc.py.fragments.md`](scripts/sa_write_sources_doc.py.fragments.md) (1 line) |
| `scripts/subsample_corpus.py` | 'stratified subsample -> corpus_v1.jsonl' (README) | name only | - |
| `scripts/train.py` | Training library: data and CV families, the stacked model's fit, thresholds and profiles; `ESSAY_WEIGHT`, `fit_eval` (code; summary) | fragments | [`scripts/train.py.fragments.md`](scripts/train.py.fragments.md) (104 lines) |
| `tests/test_core.py` | 'formula checks, chunking/normalisation/prose invariants' (README) | name only | - |
| `tests/test_essays.py` | 'Checks for the school-essay round: placeholder filling, ASAP decoding/tags, held-out rules, comparison helpers' (docstring) | fragments | [`tests/test_essays.py.fragments.md`](tests/test_essays.py.fragments.md) (58 lines; 1 block(s) of unknown position) |

Not project files, so not listed: the workflow scripts under `/root/.claude/.../workflows/scripts/` (verify-readme-r2, overfit-audit), the scratchpad helpers of the lost session (`scan2.py`, `pre_kaggle.sh`, `fpr.py`, `readme_fix2.py`, `fewshot_criteria.md` ...), and files of cloned datasets (e.g. PELIC's README, LICENSE, requirements.txt). Data, feature, model and result files (data/raw, data/processed, results/, bundle/) are outside this folder's scope.

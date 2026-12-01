# Independent verification of `claims__fe7f223ad4b900ac.md` (bundle fe7f223ad4b900ac, run B_r1)

Method: own code in this directory (`v_*.py`; outputs `*.json`), run with `.venv/bin/python -I`, using cached
results only and without reading `scripts/audit_m6.py`. Data: the 30,137 corpus rows minus the 58 `audit_B_r1.json`
exclusions, which gives 30,079 rows (21,386 train, 8,217 test, 476 mixed). The training shingle index uses
`detector.textutil.shingles`. `v_compare.py` parses every table row of the claims and compares it with the
recomputation (`compare.json`).

**Verdicts: 11 confirmed, 5 corrected (C1, C5, C6, C11, C12), 0 refuted, 0 unverifiable.**

| claim | verdict | recomputed / correction |
|---|---|---|
| C1 | corrected | All 18 rows reproduce for docs, >=3, >=10, AUROC all/clean and human/AI 'likely' all/clean. The cached per-document contamination matches mine for all 10,657 documents. But the columns "largest share in one row" and ">= 30% of shingles" hold the union share (shingles found in any training row), not the share in one row. One-row values: asap_claude 0.006 (claim 0.007), bench2026 0.071 (0.089), ellipse 0.012 (0.018), fullia 0.002 (0.003), humdet 0.004 (0.007), ib 0.23 (0.591), kaggle 0.182 (0.338), textbook 0.002 (0.005). >=30% in one row: ib 0 (1), kaggle 0 (1). |
| C2 | confirmed | 8,217 test rows: 195 >=3, 0 >=10, 0 >=20% in one row (max shared 9). Not claimed: 8 of 476 mixed rows share >=3. |
| C3 | confirmed | Threshold 2.88845. All: n 4883, AUROC 0.9834, TPR 2466/3456 = 71.4%, FPR 14/1427 = 1.0%. Without >=3: n 4830, 0.9833, 2432/3408 = 71.4%, 14/1422 = 1.0%. (In-distribution view, not claimed: 142 such rows; AUROC 0.9678 -> 0.9661 without them.) |
| C4 | confirmed | 0 of 14,957 units in both splits. Caveat: the 59 opus_paraphrase test rows (in-distribution) paraphrase training rows from 18 sources, and 10 of them share >=3 shingles with training. This is documented as seeded_from_train, but the unit count cannot see it. |
| C5 | corrected | 27 rows against 10,657 documents: confirmed. But the 13 truth-mirror nonnative.test rows (the whole subset) each copy, at 100%, a document that is in **both** bias and slop. "bias 9 / slop 4" is a tie-break (decision 006 says 11/2); the right line is "13 -> bias and slop". The other 14 rows match. |
| C6 | corrected | All 49 rows reproduce under the stated rule (0 numeric mismatches). But the "same-model" counts are wrong for several rows: kaggle chat-gpt 0, while 631 rows are named chatgpt/ChatGPT and 968 gpt-3.5-turbo*; bias ChatGPT-3.5 150 (ArGPT's label only; about 1,772 ChatGPT/gpt-3.5 rows); bias GPT-4 310, which includes 18 GPT-4-Turbo rows (`gpt-4-1106-preview` stripped to `gpt-4`) and misses 55 `gpt4`/`GPT4` rows (GPT-4 proper 347); fewshot llama3.2-3b 0 vs 1. The digit-dash-digit join merges size suffixes (`llama-3.3.70b`). The kaggle pseudonyms cannot match PaLM-era rows. humdet `claude` 114 are unversioned older Claude rows. gedecmp's "same-model" rows are same-dataset rows (GEDE: 356 of 388 and 378 of 548). Contamination is hidden: clean-only 'likely' for LLMIT ULM 340B is 29.8% (claim 45.9%), Bard GLM 77.8% (87.5%), chat-gpt 87.5% (72.1%). |
| C7 | confirmed | All 11 vendors match under the stated rule. Rule errors: EleutherAI GPT-J/Neo/NeoX (184 OOF rows, 0 'likely') and mGPT count as OpenAI; babbage/curie/ada (109) and QwQ (13) count as other. Fixed: OpenAI OOF 52.5% (n 3827), other 28.1% (n 844), Alibaba held-out 77.6% (n 76). |
| C8 | confirmed | All 29 families match (A threshold 2.82875, B 2.88845). A equals B minus exactly the 1,577 corpus_frontier training rows. The claude_gen "held-out" families share their four generators with 796-1,401 training rows each. |
| C9 | confirmed | 30,079/30,079 identical (the superseded pair too). So this repeat shows no run-to-run variance, despite CLAUDE.md's statement that training is not bit-reproducible. |
| C10 | confirmed | 18 docs_eval caches (and 18 summaries), with fe7f223ad4b900ac in both the name and the content. |
| C11 | corrected | The 6 listed reports reproduce. Omitted: `results/smoke/reports/B_smoke.json` (34170f58e9da4ea9, held-out AUROC 0.9779; 13:41, before B_r1, gitignored). Added after the claims by the running retraining: B_r3 4f854e83055de7b9 (0.9862), B_r4 4f01d72d258a6308 (0.9862), A_r2 b96e92c921f5f4e5 (0.9799). |
| C12 | corrected | The hashes and times are right, but first-commit time is not result time. By mtime, the bias (14:53), humdet (14:57) and bench2026 (15:05) results existed before decision 005 (15:07:36). With slop (15:07:42) and persuade (15:10:55), they existed before decision 006 (15:12:41), which the list omits. Decision 001 (13:30) does precede B_r1 (14:50). |
| C13 | confirmed | Schema 3, n_rounds 62 (median of [229, 45, 52, 156, 62]), booster 62 trees, sha256[:16] = fingerprint. Read with a stub unpickler. |
| C14 | confirmed | 8 rows match the TSV. The HF download metadata of the 4 models on disk records the same commits. The few-shot models are deleted (verifiable only as recorded). |
| C15 | confirmed | 22 caches, revisions, complete, counts. Also: ids equal the frozen ids and every sha256 matches the text. Baselines cover 11 of 18 sets. |
| C16 | confirmed | Versions as claimed; the .venv matches the lock for all 86 pins. |

## Additional findings

1. **slop and bias are not independent.** All 249 slop human documents, and 126 of its 201 mixed documents, are >=50% copies of bias documents. Slop's human FPR and AUROC reuse bias's humans.
2. **In-distribution sets and hidden contamination.** gedecmp comes from GEDE, a training source with 734 rows of the same generators. Kaggle overlaps DAIGT training rows (742 documents with its human rows, 391 with its AI rows) and truth-mirror essays. Clean-only kaggle AUROC is 0.8116 and AI 'likely' 16.5%. C6's per-generator rates include the contaminated documents.
3. **Decision-005 label noise is in B_r1.** 39 RaidarLLMDetect News/Human.json rows labelled human contain GPT text. They produce 31 of the 58 out-of-fold human 'likely' false positives. The claims do not mention them.
4. **The 'very likely' tier never fires.** Threshold 3.56345: 0 of 10,657 documents reach it (max logit 3.459), 0 held-out rows, 6 OOF rows.
5. **The name and vendor rules misassign models** (C6, C7): ChatGPT aliases are missed, GPT-4 Turbo is folded into GPT-4, EleutherAI models count as OpenAI.
6. **More test-set reuse than C10-C12 show.** A smoke-run held-out view preceded B_r1. Evaluation results existed before decisions 005/006. Three later runs have held-out views.

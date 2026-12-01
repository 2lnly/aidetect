# Round 2: re-verification of the changed claims (bundle fe7f223ad4b900ac)

The scripts are `v_round2.py`, `v_compare2.py` and `v_normcheck.py`; their outputs are `round2.json`, `compare_round2.json` and `normcheck.json`. The rule definitions (`norm_model`, `ALIASES`, `SET_ALIASES`, `VENDORS`) are transcribed from `scripts/audit_m6.py`, and nothing else from that file was read. Every number is from my own code, using `audit_B_r1.json` and cached files only.

**10 re-checked claims: 10 confirmed, 0 mismatches.**

| claim | verdict | notes |
|---|---|---|
| C1 | confirmed | 18/18 rows, including both the "anywhere" and the "in one row" columns. |
| C5 | confirmed | 27 rows; the 13 truth-mirror rows are listed under bias + slop. |
| C6 | confirmed | 375 / 340 / 14 / 14. All 18 sets were checked, and no other pair reaches 50%. |
| C7 | confirmed | 0 of 10,657 documents are 'very likely'; max logit 3.459 < 3.56345. |
| C8 | confirmed | 49/49 rows, every column, including 'likely, clean' and the top source. kaggle chat-gpt -> gpt-4 is backed by the project record (archive FACTS: chat-gpt = GPT-4), so I withdraw my round-1 GPT-3.5 assumption. Minor approximations remain: deepseek-chat is kept apart from deepseek-chat-v3/v3.1 (4 rows); kimi-k2-thinking is merged into kimi-k2 (1 row); humdet 'claude' is unversioned. |
| C9 | confirmed | 17/17 vendors. Residual mislabels: optimus-alpha (1 row) counts as Meta via `^opt`, mgpt (2) as OpenAI, mpt (12) as other. Each affects 2 or fewer rows. |
| C12 | confirmed | 18 caches for fe7f223ad4b900ac and 7 for 4f854e83055de7b9. This claim changed although it was listed as unchanged, and the count may grow while evaluation runs. |
| C13 | confirmed | All 10 distinct fingerprints that have held-out views are listed. |
| C14 | confirmed | The commits for decisions 006 and 007 and all 18 summary mtimes match. |
| C16 | confirmed | 2 new rows (qwen3-4b, qwen3-8b) match the TSV and the local download metadata. This claim also changed although it was listed as unchanged. |

# `scripts/gen_fewshot.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Few-shot student-imitation essays from local models (raw completion).
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Notes

* The traceback is from the smollm3-3b generation run that failed with RemoteDisconnected; its line numbers are those of the file as that run loaded it. The transcript shows no edit to gen_fewshot.py.

## Records used

* [579] `sed -n 150,195p data/raw/fewshot_gen/run.log` (a Python traceback through gen_fewshot.py)

## Fragments, in file order

### Lines known from a Python traceback (record [579])

A traceback in `data/raw/fewshot_gen/run.log` (printed at [579], the smollm3-3b run's `http.client.RemoteDisconnected` failure) shows these source lines of gen_fewshot.py. A traceback strips the original indentation, so it is not shown; the enclosing function is given instead.

| line | in | source line (indentation not known) |
|---|---|---|
| 89 | `complete` | `with urllib.request.urlopen(req, timeout=3600) as r:` |
| 141 | `main` | `text, stop = complete(args.port, prompt, temp, top_p, n_predict, args.seed * 1000 + i)` |
| 164 | `<module>` | `main()` |

Nothing else of this file's code appears in the transcript.

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **scripts/gen_fewshot.py:**
>   - Raw /completion with 3 training PERSUADE examples on 10 non-Kaggle PROMPTS; temperature 1.0–1.6, min_p 0.05, top_k 0, top_p 1.0.
>   - `first_words()` cuts examples at a paragraph boundary.
>   - Strict copy check (≥25 shingles with one example, or >10% overall → rejected).
>   - Request retry with a server health check; meta recorded.

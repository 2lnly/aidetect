# `scripts/extract_assistant.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Assistant-context feature extraction and store merging.
* Known: 11 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [603] `grep -n "add_argument" scripts/extract_assistant.py; grep -n "also_done\|also-done" scripts/extract_assistant.py`

## Fragments, in file order

*Lines 1-54: missing.*

### Lines 55-64 (from [603])

````python
    ap.add_argument("--corpora", required=True)
    ap.add_argument("--feats", required=True, help="comma-separated feature files or globs")
    ap.add_argument("--observer", default=f"{ROOT}/models/qwen3-0.6b")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default=f"{ROOT}/results/feats/assistant__qwen3-0.6b.pkl")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: only ids whose stable hash %% n == i (run n processes, then --merge)")
    ap.add_argument("--merge", default="", help="comma-separated shard outputs to merge into --out, then exit")
    ap.add_argument("--also-done", default="", help="another store whose ids are done (read once at start)")
````

*Lines 65-88: missing.*

### Line 89 (from [603])

````python
    other = set(pickle.load(open(args.also_done, "rb"))["scores"]) if args.also_done and os.path.exists(args.also_done) else set()
````

*Line 90 onwards: missing (length of the file unknown).*

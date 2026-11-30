# `scripts/extract.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): PairScorer feature extraction (resumable .pkl.part stream).
* Known: 9 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [289] `grep -n "part\|also-skip\|exists" scripts/extract.py`

## Fragments, in file order

*Lines 1-2: missing.*

### Line 3 (from [289])

````python
Resumable: results are appended to a .pkl.part stream and skipped on restart.
````

*Lines 4-33: missing.*

### Line 34 (from [289])

````python
    ap.add_argument("--also-skip", default="", help="comma-separated other .part files whose ids are done")
````

*Lines 35-40: missing.*

### Line 41 (from [289])

````python
    part = args.out + ".part"
````

*Lines 42-43: missing.*

### Line 44 (from [289])

````python
    with open(args.out + ".meta.json", "w") as fh:  # lets readers use the .part stream mid-run
````

*Lines 45-46: missing.*

### Lines 47-48 (from [289])

````python
    for path in [part] + [p for p in args.also_skip.split(",") if p]:
        if not os.path.exists(path):
````

*Lines 49-53: missing.*

### Line 54 (from [289])

````python
                except Exception:  # EOF or a partially written last record
````

*Lines 55-60: missing.*

### Line 61 (from [289])

````python
    with open(part, "ab") as fh:
````

*Lines 62-83: missing.*

### Line 84 (from [289])

````python
    with open(part, "rb") as fh:
````

*Line 85 onwards: missing (length of the file unknown).*

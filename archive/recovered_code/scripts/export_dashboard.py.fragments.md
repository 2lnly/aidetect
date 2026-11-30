# `scripts/export_dashboard.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Exports dashboard CSV tables.
* Known: 5 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [846] Python replace script on scripts/bench_compare.py, then `grep -n "def export_comparison" -A40 scripts/export_dashboard.py | grep -n ...`

## Fragments, in file order

*Lines 1-161: missing.*

### Line 162 (from [846])

````python
    texts caught, AUROC, each at the detector's own rule) and kaggle_generators.csv."""
````

*Lines 163-169: missing.*

### Lines 170-171 (from [846])

````python
    names = {"asap": "ASAP grades 7-10", "persuade": "PERSUADE grades 6-12", "ellipse": "ELLIPSE English learners",
             "kaggle": "Kaggle competition test essays"}
````

*Lines 172-179: missing.*

### Line 180 (from [846])

````python
    for key in ("asap", "persuade", "ellipse", "kaggle"):
````

*Lines 181-192: missing.*

### Line 193 (from [846])

````python
        for name, x in sl["rates"].items():
````

*Line 194 onwards: missing (length of the file unknown).*

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **scripts/export_dashboard.py:**
>   - `export_comparison(tag)` writes essay_sets.csv (with n_scored), comparison.csv and kaggle_generators.csv from results/bench/comparison_<tag>.json.
>   - Args `--comparison-tag final2`, `--only-comparison`; imports NAMES from bench_compare.

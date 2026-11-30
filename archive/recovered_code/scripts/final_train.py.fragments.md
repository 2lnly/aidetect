# `scripts/final_train.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Trains the final models A and B; CORPORA and feature_files().
* Known: 13 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [428] `sed -n 160,200p scripts/build_essays.py; grep -n "ESSAYS_OUT\|OUT =" scripts/build_essays.py; grep -n "^CORPORA" -A12 scripts/final_train.py`

## Fragments, in file order

*Lines 1-27: missing.*

### Lines 28-40 (from [428])

````python
CORPORA = [f"{ROOT}/data/processed/{c}.jsonl" for c in (
    "corpus_v3", "corpus_phase3", "corpus_r9", "corpus_sa2", "corpus_redteam", "corpus_extra", "corpus_extra_r2",
    "corpus_aug", "corpus_humanizer", "corpus_humanizer2", "corpus_r11", "corpus_extra_r11", "corpus_essays",
    "corpus_r13", "corpus_extra_r13")]


def feature_files():
    """Every PairScorer feature file: the finished pickle where it exists, otherwise its .part stream."""
    out = []
    for p in sorted(glob.glob(f"{ROOT}/results/feats/corpus_*__qwen3.pkl*")):
        if p.endswith(".pkl") or (p.endswith(".part") and not os.path.exists(p[: -len(".part")])):
            out.append(p)
    return out
````

*Line 41 onwards: missing (length of the file unknown).*

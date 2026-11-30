# `scripts/build_gen_corpus.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Supplementary corpus from generated documents not yet in a corpus file.
* Known: 40 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [162] `head -30 scripts/final_run2.sh; cat scripts/extract_essays.sh | head -30; grep -n "add_argument" ...; sed -n 1,25p scripts/exp_essay_weight.py`
* [172] `sed -n 1,40p scripts/build_gen_corpus.py; sed -n 1,34p scripts/build_extra_chunks.py`

## Fragments, in file order

### Lines 1-40 (from [162], [172])

````python
"""Supplementary corpus from generated documents that are not yet in an existing corpus file.

  python scripts/build_gen_corpus.py --exclude data/processed/corpus_v1.jsonl --out data/processed/corpus_v1b.jsonl
Full-length documents (*_fullia batches) are evaluated as whole documents by
eval_docs.py and are skipped here.
"""
import argparse
import json
import random
import sys

ROOT = "/home/user/ai-detector"
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/scripts")
from build_corpus import MAX_TOKENS, MIN_WORDS, dedup_key, gen_split, h  # noqa: E402
from clean_corpus import clean  # noqa: E402
from detector.api import chunk_text  # noqa: E402
from detector.chunking import ProseView  # noqa: E402
from detector.prose import is_prose  # noqa: E402
from gen_loader import load_generated  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{ROOT}/models/qwen3-0.6b")
    have_batches, seen = set(), set()
    for path in filter(None, args.exclude.split(",")):
        for l in open(path):
            r = json.loads(l)
            if r["source"] in ("claude_gen", "local_gen"):
                have_batches.add(r["subset"])
            seen.add(dedup_key({0: "human", 1: "ai", -1: "mixed"}.get(r["label"], "x"), r["text"]))
    rows = []
    for d in load_generated():
        if d["batch"] in have_batches or d["batch"].endswith("_fullia"):
            continue
````

*Line 41 onwards: missing (length of the file unknown).*

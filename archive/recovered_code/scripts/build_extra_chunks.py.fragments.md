# `scripts/build_extra_chunks.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Extra chunks per Claude-written / red-team document.
* Known: 36 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [162] `head -30 scripts/final_run2.sh; cat scripts/extract_essays.sh | head -30; grep -n "add_argument" ...; sed -n 1,25p scripts/exp_essay_weight.py`
* [172] `sed -n 1,40p scripts/build_gen_corpus.py; sed -n 1,34p scripts/build_extra_chunks.py`

## Fragments, in file order

### Lines 1-36 (from [162], [172])

````python
"""More chunks per modern-AI document: every chunk of each Claude-written (claude_gen) and red-team document
besides the one already stored, as extra rows with the base row's split, group and metadata.

The hidden-state probes, the strongest features, need many examples of current chat-model text; most of these
documents are 2-5 chunks long but contributed one chunk each. Chunks are cut exactly as at inference
(ProseView + chunk_text); a chunk sharing more than half of its words with the stored chunk is skipped.

  python scripts/build_extra_chunks.py --corpora data/processed/corpus_v3.jsonl,... --out data/processed/corpus_extra.jsonl
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

ROOT = "/home/user/ai-detector"
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/scripts")
from build_corpus import MAX_TOKENS, MIN_WORDS  # noqa: E402
from clean_corpus import clean  # noqa: E402
from detector.api import chunk_text  # noqa: E402
from detector.chunking import ProseView  # noqa: E402
from detector.normalize import normalize  # noqa: E402
from detector.prose import is_prose  # noqa: E402
from gen_loader import load_generated  # noqa: E402


def words(t):
    return Counter(re.findall(r"\w+", t.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", required=True)
    ap.add_argument("--out", required=True)
````

*Line 37 onwards: missing (length of the file unknown).*

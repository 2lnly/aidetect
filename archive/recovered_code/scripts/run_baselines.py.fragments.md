# `scripts/run_baselines.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Runs open detectors (Desklib v1.01, OpenAI RoBERTa) on the evaluation sets.
* Known: 36 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [424] `cat scripts/final_run.sh | head -40; grep -n "add_argument" scripts/run_baselines.py; grep -n "CORPORA\|def main\|dry" scripts/build_essays.py`
* [774] `sed -n 1,30p scripts/run_baselines.py | head -30; grep -n "load_set\|def main" scripts/run_baselines.py`

## Fragments, in file order

### Lines 1-30 (from [774])

````python
"""Run open detectors on the same documents as our evaluation sets (scripts/eval_docs.py ids), for bench_compare.py.

  python scripts/run_baselines.py --det desklib --set bias [--threads 2]
  python scripts/run_baselines.py --det openai-roberta --set asap

Detectors (fetched by scripts/fetch_baselines.py; loaded without executing any downloaded code):
  desklib         Desklib AI Text Detector v1.01: DeBERTa-v3-large, attention-masked mean pooling, one linear unit;
                  P(AI) = sigmoid(logit) on the first 768 tokens (its README's settings; README threshold 0.5).
                  RAID leaderboard: 94.87% of AI texts detected at 5% FPR (non-adversarial).
  openai-roberta  OpenAI's 2019 GPT-2 output detector, RoBERTa-base (Hugging Face port); P(AI) = softmax index 0
                  ("fake", as in OpenAI's detector/server.py) on the first 510 tokens; threshold 0.5.
Scores are cached per document in results/bench/baseline_<det>__<set>.json: {"docs": {id: {score, label, sha}},
"complete": bool}, written atomically; a document whose text changed (sha of the scored text) or that has no sha
(the older bare {id: record} caches) is scored again, and
"complete" is set only when every document of the set has a current score.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

ROOT = "/home/user/ai-detector"
sys.path.insert(0, f"{ROOT}/scripts")
BASE = f"{ROOT}/models/baselines"


````

*Lines 31-91: missing.*

### Line 92 (from [774])

````python
def main():
````

*Line 93: missing.*

### Lines 94-96 (from [424])

````python
    ap.add_argument("--det", required=True, choices=sorted(DETECTORS))
    ap.add_argument("--set", required=True)
    ap.add_argument("--threads", type=int, default=2)
````

*Lines 97-98: missing.*

### Line 99 (from [774])

````python
    from eval_docs import load_set
````

*Lines 100-111: missing.*

### Line 112 (from [774])

````python
    for did, text, meta in load_set(args.set):
````

*Line 113 onwards: missing (length of the file unknown).*

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **scripts/run_baselines.py:** records without a sha are re-scored.

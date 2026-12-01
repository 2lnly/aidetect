"""CV families, held-out families and fold assignment (REBUILD.md §6.7, decision 003 §6).

- `heldout_family(row)`: the row's own family (`meta.family`): each Claude batch (`claude_gen:<batch>`) and each
  red-team batch separate, HumanizerBench's held-out tools ("frontier:HumanizerBench") separate from its seen tools.
- `cv_family(row, merges)`: the family used to build folds: the audit's merges of training families that share human
  documents, then the recorded merges: the four essay sources, the Claude school-essay batches and few-shot groups
  form `school_essays`; all student writing is `student_academic`; every other Claude batch is `claude_gen`, every
  red-team batch `redteam`; HumanizerBench's held-out and seen tools stay apart.
- `assign_folds(...)`: families to K folds once, balanced by training rows (largest first into the fold with the
  fewest rows, ties by fold id), saved to data/processed/folds.json and never changed; a family added later goes to
  the fold with the fewest training rows at that point.
"""
import json
import os
import re
from collections import Counter

from corpus.corpora import ESSAY_SOURCES, PROCESSED

FOLDS = os.path.join(PROCESSED, "folds.json")
SEEDED_FROM_TRAIN = {"opus_paraphrase"}


def heldout_family(row):
    return row["meta"].get("family") or row["source"]


def cv_family(row, merges=None):
    f = heldout_family(row)
    f = (merges or {}).get(f, f)
    if f in ESSAY_SOURCES or f.startswith("fewshot_gen") or re.match(r"claude_gen:(e\d|asap)_", f):
        return "school_essays"
    if f.startswith("student_academic"):
        return "student_academic"
    if f.startswith("claude_gen:redteam_"):
        return "redteam"
    if f.startswith("claude_gen:"):
        return "claude_gen"
    return f


def assign_folds(train_families, k=5):
    """{family: fold}; reads and extends data/processed/folds.json (never moves a family once assigned)."""
    saved = json.load(open(FOLDS)) if os.path.exists(FOLDS) else {"k": k, "folds": {}}
    folds = saved["folds"]
    counts = Counter(train_families)
    load = Counter({i: 0 for i in range(saved["k"])})
    for f, i in folds.items():
        load[i] += counts.get(f, 0)
    new = [f for f in counts if f not in folds]
    for f in sorted(new, key=lambda x: (-counts[x], x)):
        i = min(range(saved["k"]), key=lambda j: (load[j], j))
        folds[f] = i
        load[i] += counts[f]
    if new or not os.path.exists(FOLDS):
        with open(FOLDS + ".tmp", "w") as fh:
            json.dump({"k": saved["k"], "folds": dict(sorted(folds.items())),
                       "note": "families to folds, assigned once before the first training run (decision 003)"},
                      fh, indent=1)
        os.replace(FOLDS + ".tmp", FOLDS)
    return folds

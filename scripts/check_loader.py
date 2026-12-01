"""Run a raw-dataset loader and summarise what it yields (validation for corpus/loaders/<name>.py).

  .venv/bin/python -I scripts/check_loader.py NAME [--show 2] [--json out.json]
"""
import argparse
import json
import statistics
from collections import Counter

from corpus import loaders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--show", type=int, default=0, help="print the first 200 characters of N docs per label")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    ids, dup, empty = set(), 0, 0
    by = Counter()
    words = {0: [], 1: [], -1: []}
    shown = Counter()
    n = 0
    for d in loaders.load(args.name):
        n += 1
        if d["doc_id"] in ids:
            dup += 1
        ids.add(d["doc_id"])
        if not d["text"].strip():
            empty += 1
        by[(d["label"], d["generator"], d["subset"], d["variant"], d["domain"], d["lang"])] += 1
        words[d["label"]].append(len(d["text"].split()))
        if shown[d["label"]] < args.show:
            shown[d["label"]] += 1
            print(f"--- {d['doc_id']} label={d['label']} gen={d['generator']} subset={d['subset']} "
                  f"group={d['group']} variant={d['variant']} meta={json.dumps(d['meta'])[:200]}")
            print(repr(d["text"][:200]))
    print(f"\n{args.name}: {n} docs, {dup} duplicate doc_ids, {empty} empty texts")
    for lab in (0, 1, -1):
        if words[lab]:
            w = words[lab]
            print(f"label {lab}: {len(w)} docs, words median {statistics.median(w):.0f}, "
                  f"<50 words {sum(x < 50 for x in w)}")
    print("label | generator | subset | variant | domain | lang : count")
    for k, v in sorted(by.items(), key=lambda kv: (-kv[1], str(kv[0])))[:80]:
        print(" | ".join(map(str, k)), ":", v)
    if len(by) > 80:
        print(f"... {len(by) - 80} more combinations")
    if args.json:
        json.dump({"n": n, "dup": dup, "empty": empty,
                   "by": [[*map(str, k), v] for k, v in sorted(by.items(), key=str)]}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()

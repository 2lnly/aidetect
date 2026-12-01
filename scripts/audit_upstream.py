"""Score-free upstream label check of RaidarLLMDetect News (decision 005). No detector score is read.

Raidar's News domain is Ghostbuster's Reuters data. Every text of News/Human.json and News/GPT.json is matched by
8-word shingles against Ghostbuster's reuter/ files (human; gpt, gpt_prompt1, gpt_prompt2, gpt_semantic,
gpt_writing, claude): the file sharing the most shingles, counted when it holds >= 50% of the text's shingles.
Every corpus row from News/Human.json is excluded unless its text matches a Ghostbuster human file.

Writes data/processed/manual_exclusions.json ({row id: reason}, merged with any entries already there) and prints
the match table of decision 005. Applied by scripts/audit_corpus.py.

  .venv/bin/python -I scripts/audit_upstream.py
"""
import glob
import json
import os
from collections import Counter, defaultdict

from corpus.build import read_jsonl
from corpus.corpora import PROCESSED, existing
from detector.textutil import shingles

RAW = os.path.join(os.path.dirname(PROCESSED), "raw")
MANUAL = os.path.join(PROCESSED, "manual_exclusions.json")
GB_FOLDERS = ("human", "gpt", "gpt_prompt1", "gpt_prompt2", "gpt_semantic", "gpt_writing", "claude")
SHARE = 0.5


def ghostbuster_index():
    idx, kind = defaultdict(set), {}
    for folder in GB_FOLDERS:
        for f in sorted(glob.glob(os.path.join(RAW, "ghostbuster-data", "reuter", folder, "*", "*.txt"))):
            key = os.path.relpath(f, os.path.join(RAW, "ghostbuster-data"))
            kind[key] = "human" if folder == "human" else "AI"
            with open(f, encoding="utf-8", errors="replace") as fh:
                for s in shingles(fh.read()):
                    idx[s].add(key)
    return idx, kind


def match(text, idx):
    sh = shingles(text)
    c = Counter(k for s in sh for k in idx.get(s, ()))
    if not sh or not c:
        return None, 0.0
    k, n = c.most_common(1)[0]
    return k, n / len(sh)


def main():
    idx, kind = ghostbuster_index()
    print("Ghostbuster reuter files:", dict(Counter(kind.values())))
    res = {}
    for fn in ("Human", "GPT"):
        with open(os.path.join(RAW, "RaidarLLMDetect", "News", f"{fn}.json")) as fh:
            rows = json.load(fh)
        tally = Counter()
        for i, r in enumerate(rows):
            k, share = match(r["input"], idx)
            tag = "no match" if k is None else (kind[k] if share >= SHARE else "weak")
            tally[tag] += 1
            res[f"News/{fn}.json:{i}"] = (tag, k, share)
        print(f"News/{fn}.json: {len(rows)} texts, {dict(tally)}")
    manual = json.load(open(MANUAL)) if os.path.exists(MANUAL) else {}
    added, kept = Counter(), Counter()
    for p in existing():
        for r in read_jsonl(p):
            rid = r["id"]
            if not rid.startswith("RaidarLLMDetect:News/Human.json:"):
                continue
            doc = rid[len("RaidarLLMDetect:"):].split(":")
            tag, k, share = res[f"{doc[0]}:{doc[1]}"]
            if tag == "human":
                kept[r["split"]] += 1
                continue
            where = {"AI": f"its text is {100 * share:.0f}% Ghostbuster {k} (GPT/Claude-written upstream)",
                     "weak": f"its best upstream match ({k}) holds only {100 * share:.0f}% of its shingles",
                     "no match": "its text matches no Ghostbuster Reuters file"}[tag]
            manual[rid] = ("decision 005: RaidarLLMDetect News/Human.json mixes in GPT text (141 of its 730 texts are "
                           f"Ghostbuster reuter/gpt* articles); {where}")
            added[(r["split"], tag)] += 1
    with open(MANUAL + ".tmp", "w") as fh:
        json.dump(dict(sorted(manual.items())), fh, indent=1)
    os.replace(MANUAL + ".tmp", MANUAL)
    print(f"excluded rows by (split, upstream match): {dict(added)}; kept (confirmed human): {dict(kept)}")
    print(f"wrote {MANUAL} ({len(manual)} entries)")


if __name__ == "__main__":
    main()

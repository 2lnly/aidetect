"""corpus_student: pre-ChatGPT student writing (decision 003 §5-6), one CV family ("student_academic").

Reads data/raw/student_academic/docs/sa_*.json (anonymised; scripts/coursework_*.py). Up to 3 chunks per document
(the random chunk of decision 003 §4, then up to 2 more in random.Random(h(id)) order), every chunk with the
document's split: h(id) % 5 == 0 -> test (about 20%). Only documents with pre_chatgpt == true are used. Rows:
source "student_academic", group "student_academic:<doc id>", meta.family "student_academic".

  .venv/bin/python -I scripts/build_student.py
"""
import glob
import json
import os
import random
from collections import Counter

from corpus.build import dedup_key, doc_chunks, pick_chunk, read_jsonl, tokenizer, write_jsonl
from corpus.corpora import PROCESSED, before, path
from detector.textutil import h

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "data", "raw", "student_academic", "docs")
MAX_CHUNKS = 3


def main():
    tok = tokenizer()
    seen = set()
    for p in before("corpus_student"):
        for r in read_jsonl(p):
            seen.add(r["meta"].get("dedup_key"))
    rows, skipped = [], Counter()
    for p in sorted(glob.glob(os.path.join(DOCS, "sa_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        if not d.get("pre_chatgpt"):
            skipped["not pre-ChatGPT"] += 1
            continue
        did = d["id"].replace(" ", "_")
        rid = f"student_academic:{did}"
        norm, _, chunks = doc_chunks(d["text"], tok)
        if not chunks:
            skipped["too short"] += 1
            continue
        key = dedup_key(norm)
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)
        i0, _ = pick_chunk(rid, chunks)
        if i0 is None:
            skipped["too short"] += 1
            continue
        order = [i0] + [j for j in random.Random(h(rid)).sample(range(len(chunks)), len(chunks)) if j != i0]
        order = [j for j in order if len(chunks[j].split()) >= 50][:MAX_CHUNKS]
        split = "test" if h(rid) % 5 == 0 else "train"
        for k, j in enumerate(order):
            rows.append({"id": rid if k == 0 else f"{rid}:x{k - 1}", "text": chunks[j], "label": 0, "split": split,
                         "source": "student_academic", "subset": d.get("doc_type") or "", "group": rid,
                         "generator": "human", "domain": "student_writing", "variant": "plain",
                         "meta": {"family": "student_academic", "doc_type": d.get("doc_type"),
                                  "subject": d.get("subject"), "year": d.get("year"), "chunk_index": j,
                                  "n_chunks": len(chunks), "full_words": len(norm.split()),
                                  "dedup_key": key if k == 0 else None}})
    write_jsonl(path("corpus_student"), rows)
    rep = {"rows": len(rows), "documents": len({r["group"] for r in rows}),
           "by_split": dict(Counter(r["split"] for r in rows)), "skipped": dict(skipped),
           "by_doc_type": dict(Counter(r["subset"] for r in rows if ":x" not in r["id"]))}
    json.dump(rep, open(os.path.join(PROCESSED, "report_corpus_student.json"), "w"), indent=1)
    print(rep)


if __name__ == "__main__":
    main()

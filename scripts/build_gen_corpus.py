"""Corpora of the generated documents (decision 003 §1, decision 004).

  .venv/bin/python -I scripts/build_gen_corpus.py --corpus corpus_claude
      (then corpus_redteam, corpus_extra, corpus_essays_claude, corpus_extra_essays, in this order)

- corpus_claude: general batches (g*) and the paraphrase batch, one chunk per document.
- corpus_redteam: red-team batches (redteam_*), one chunk per document.
- corpus_extra: every further chunk of the corpus_claude and corpus_redteam documents (ids <id>:x0, :x1, ...;
  meta.extra_chunk_of), with the base row's split and group; a chunk sharing more than half of its words with the
  stored chunk is skipped (FACTS §1.4).
- corpus_essays_claude: school-essay batches (e*, asap_*) and the polished mixed class (polish_*, from
  data/raw/private_gen/, split "mixed").
- corpus_extra_essays: further chunks of corpus_essays_claude's AI documents.
Splits from SPLITS.json: training batches -> train; held-out, seeded and ASAP batches -> test; fullia batches are
evaluation-only documents (no rows). Rows: source "claude_gen" (red-team: "redteam"), subset = batch,
group = "claude_gen:<batch>", meta.family = "claude_gen:<batch>" (each batch its own held-out family).
"""
import argparse
import glob
import json
import os
import re
from collections import Counter

from corpus.build import (dedup_key, doc_chunks, pick_chunk, read_jsonl, row_id, tokenizer,  # noqa: F401
                          write_jsonl)
from corpus.corpora import PROCESSED, before, path
from corpus.gen import GEN, document_text, load_generated, splits

PRIVATE = os.path.join(os.path.dirname(GEN), "private_gen")
SELECT = {
    "corpus_claude": lambda b: re.match(r"g\d_", b) or b == "opus_paraphrase",
    "corpus_redteam": lambda b: b.startswith("redteam_"),
    "corpus_essays_claude": lambda b: re.match(r"(e\d|asap)_", b) or b.startswith("polish_"),
}
BASES = {"corpus_extra": ("corpus_claude", "corpus_redteam"), "corpus_extra_essays": ("corpus_essays_claude",)}


def load_private(prefix):
    for d in sorted(glob.glob(os.path.join(PRIVATE, f"{prefix}*", ""))):
        batch = os.path.basename(os.path.dirname(d))
        for p in sorted(glob.glob(os.path.join(d, "[0-9][0-9][0-9].json"))):
            doc = json.load(open(p, encoding="utf-8"))
            doc["role"] = "mixed"
            yield doc


def split_of(role):
    return {"train": "train", "heldout": "test", "seeded": "test", "mixed": "mixed"}.get(role)


def words(t):
    return Counter(re.findall(r"\w+", t.lower()))


def base_rows(corpus, tok):
    seen = {}
    for p in before(corpus):
        for r in read_jsonl(p):
            seen.setdefault(r["meta"].get("dedup_key"), r["id"])
    sel = SELECT[corpus]
    docs = [d for d in load_generated() if sel(d["batch"])]
    if corpus == "corpus_essays_claude":
        docs += list(load_private("polish_"))
    rows, skipped = [], Counter()
    for d in docs:
        split = split_of(d["role"])
        if split is None:
            skipped[f"role {d['role']}"] += 1
            continue
        text, steps = document_text(d["text"], d["id"])
        norm, flags, chunks = doc_chunks(text, tok)
        if not chunks:
            skipped["too short"] += 1
            continue
        key = dedup_key(norm)
        if key in seen:
            skipped["duplicate"] += 1
            continue
        i, ch = pick_chunk(d["id"], chunks)
        if ch is None:
            skipped["too short"] += 1
            continue
        seen[key] = d["id"]
        label = -1 if d["role"] == "mixed" else 1
        src = "redteam" if d["batch"].startswith("redteam_") else "claude_gen"
        meta = {"model": d["model"], "alias": d["alias"], "genre": d.get("genre"), "style": d.get("style"),
                "task": d["task"], "family": f"claude_gen:{d['batch']}", "doc_steps": steps,
                "full_words": len(norm.split()), "n_chunks": len(chunks), "chunk_index": i, "dedup_key": key,
                "role": d["role"]}
        if d.get("inputs"):
            meta["inputs"] = d["inputs"]
        rows.append({"id": d["id"], "text": ch, "label": label, "split": split, "source": src,
                     "subset": d["batch"], "group": f"claude_gen:{d['batch']}", "generator": d["model"],
                     "domain": "essay" if re.match(r"(e\d|asap|polish)_", d["batch"]) else "other",
                     "variant": "plain" if label == 1 else "polished", "meta": meta})
    return rows, skipped


def extra_rows(corpus, tok):
    want = {}
    for b in BASES[corpus]:
        for r in read_jsonl(path(b)):
            if r["label"] == 1:
                want[r["id"]] = r
    docs = {d["id"]: d for d in load_generated()}
    rows, skipped = [], Counter()
    for rid, base in want.items():
        d = docs.get(rid)
        if d is None:
            skipped["document not found"] += 1
            continue
        text, _ = document_text(d["text"], d["id"])
        _, _, chunks = doc_chunks(text, tok)
        bw = words(base["text"])
        k = 0
        for j, ch in enumerate(chunks):
            if j == base["meta"]["chunk_index"]:
                continue
            cw = words(ch)
            shared = sum((cw & bw).values())
            if len(ch.split()) < 50 or shared > 0.5 * sum(cw.values()):
                skipped["short or overlapping chunk"] += 1
                continue
            rows.append({**base, "id": f"{rid}:x{k}", "text": ch,
                         "meta": {**base["meta"], "extra_chunk_of": rid, "chunk_index": j}})
            k += 1
    return rows, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=sorted(list(SELECT) + list(BASES)))
    args = ap.parse_args()
    tok = tokenizer()
    rows, skipped = (extra_rows if args.corpus in BASES else base_rows)(args.corpus, tok)
    ids = Counter(r["id"] for r in rows)
    assert max(ids.values(), default=1) == 1
    write_jsonl(path(args.corpus), rows)
    c = Counter((r["split"], r["label"], r["meta"]["alias"]) for r in rows)
    rep = {"corpus": args.corpus, "rows": len(rows), "by_split_label_alias": sorted([[*k, v] for k, v in c.items()]),
           "skipped": dict(skipped), "batches": dict(Counter(r["subset"] for r in rows))}
    with open(os.path.join(PROCESSED, f"report_{args.corpus}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: rep[k] for k in ("rows", "by_split_label_alias", "skipped")}))


if __name__ == "__main__":
    main()

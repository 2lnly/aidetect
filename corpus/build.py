"""Shared corpus-building helpers (decision 003 §3-5): document -> row, dedup keys, stratified selection, splits."""
import json
import os
import random
import re
import zlib
from collections import defaultdict

from detector.chunking import MAX_TOKENS, chunk_text
from detector.normalize import normalize
from detector.prose import ProseView
from detector.textutil import h

MIN_WORDS = 50
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER_DIR = os.path.join(ROOT, "models", "qwen3-0.6b")
_TOK = {}


def tokenizer():
    if "tok" not in _TOK:
        from transformers import AutoTokenizer
        _TOK["tok"] = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    return _TOK["tok"]


def dedup_key(norm_text):
    """crc32 of the lower-cased \\w+ tokens of the first 1,000 characters of a normalised document."""
    return zlib.crc32(" ".join(re.findall(r"\w+", norm_text[:1000].lower())).encode("utf-8"))


def doc_chunks(text, tok=None):
    """(normalised text, flags, chunk strings) of a raw document; chunks empty when under MIN_WORDS of prose."""
    norm, flags = normalize(text)
    view = ProseView(norm)
    if view.prose_words() < MIN_WORDS:
        return norm, flags, []
    return norm, flags, chunk_text(norm, tok or tokenizer(), MAX_TOKENS, view)


def pick_chunk(rid, chunks):
    """The stored chunk: random.Random(h(id)).randrange(n); the first chunk if that one is under MIN_WORDS words;
    None if both are."""
    if not chunks:
        return None, None
    i = random.Random(h(rid)).randrange(len(chunks)) if len(chunks) > 1 else 0
    if len(chunks[i].split()) < MIN_WORDS:
        i = 0
        if len(chunks[0].split()) < MIN_WORDS:
            return None, None
    return i, chunks[i]


def row_id(source, loader, doc_id):
    return f"frontier:{loader}:{doc_id}" if source == "frontier" else f"{source}:{doc_id}"


def make_row(d, split, tok=None, seen=None, dup_log=None):
    """Corpus row of loader doc `d` (one chunk), or None (too short or a duplicate of a key in `seen`)."""
    rid = row_id(d["source"], d["loader"], d["doc_id"])
    norm, flags, chunks = doc_chunks(d["text"], tok)
    if not chunks:
        return None
    key = dedup_key(norm)
    if seen is not None:
        if key in seen:
            if dup_log is not None:
                dup_log.append((rid, seen[key], d["label"]))
            return None
    i, ch = pick_chunk(rid, chunks)
    if ch is None:
        return None
    if seen is not None:
        seen[key] = (rid, d["label"])
    fam = d["family"]
    group = fam if d.get("group") is None else f"{fam}:{d['group']}"
    meta = dict(d.get("meta") or {})
    meta.update(loader=d["loader"], doc_id=d["doc_id"], family=fam, full_words=len(norm.split()),
                n_chunks=len(chunks), chunk_index=i, dedup_key=key)
    if flags.get("evasion_suspected"):
        meta["evasion_flags"] = flags
    return {"id": rid, "text": ch, "label": d["label"], "split": split, "source": d["source"], "subset": d["subset"],
            "group": group, "generator": d["generator"], "domain": d["domain"], "variant": d["variant"], "meta": meta}


def strata(docs):
    """{(generator, subset, variant): docs ordered by h(group or id), then id}."""
    out = defaultdict(list)
    for d in docs:
        out[(d["generator"], d["subset"], d["variant"])].append(d)
    for k in out:
        out[k].sort(key=lambda d: (h(d["group"] if d.get("group") is not None else d["doc_id"]), d["doc_id"]))
    return dict(sorted(out.items(), key=lambda kv: tuple(map(str, kv[0]))))


def select(docs, cap, accept):
    """Round-robin over strata until `cap` documents are accepted; accept(doc) returns a row or None."""
    rows = []
    if cap <= 0:
        return rows
    lists = [list(v) for v in strata(docs).values()]
    pos = [0] * len(lists)
    while len(rows) < cap:
        progressed = False
        for j, lst in enumerate(lists):
            while pos[j] < len(lst):
                d = lst[pos[j]]
                pos[j] += 1
                r = accept(d)
                if r is not None:
                    rows.append(r)
                    progressed = True
                    break
            if len(rows) >= cap:
                break
        if not progressed:
            break
    return rows


def split_by_unit(d, modulus):
    unit = d["group"] if d.get("group") is not None else d["doc_id"]
    return "test" if h(f"{d['family']}:{unit}") % modulus == 0 else "train"


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    os.replace(path + ".tmp", path)


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)

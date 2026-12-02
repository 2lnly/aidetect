"""Augmented training rows of decision 010 -> data/processed/corpus_aug.jsonl (ignored: derived corpus text).

  .venv/bin/python -I scripts/build_aug.py --paraphrase     (Qwen3-4B paraphrases of the AI training rows; resumable)
  .venv/bin/python -I scripts/build_aug.py --build          (typo3 + synonym15 of every training row, + paraphrases)

Training rows: every corpus row with split "train" and label 0/1 that the data audit (data/processed/audit.json)
keeps. typo3 and synonym15 (corpus/attacks.py, seeded by h(attack:row id)) on every row; para_qwen4b (the prompt and
sampling of scripts/gen_attacks.py) on AI rows, a paraphrase that fails the length check twice is dropped. Texts are
normalised like corpus rows and cut at the last sentence end inside 256 reader tokens. Each augmented row copies its
source row's fields (source, subset, group, generator, domain, meta.family) and adds meta.aug_of and meta.attack.
"""
import argparse
import json
import os
import random

from corpus.attacks import ATTACKS
from corpus.build import read_jsonl, write_jsonl
from corpus.corpora import CORPORA, PROCESSED, ROOT, path
from detector.chunking import MAX_TOKENS, sentence_spans
from detector.normalize import normalize
from detector.textutil import h

OUT = os.path.join(PROCESSED, "corpus_aug.jsonl")
PARA_RAW = os.path.join(ROOT, "data", "raw", "attacks_train", "para_qwen4b.jsonl")
ATTACKS_USED = ("typo3", "synonym15", "para_qwen4b")


def training_rows():
    excl = set(json.load(open(os.path.join(PROCESSED, "audit.json")))["exclude"])
    return [r for c in CORPORA for r in read_jsonl(path(c))
            if r["split"] == "train" and r["label"] in (0, 1) and r["id"] not in excl]


def fit_limit(text, tok, limit=MAX_TOKENS):
    if len(tok(text, add_special_tokens=False)["input_ids"]) <= limit:
        return text
    best = None
    for s, e, _ in sentence_spans(text):
        if len(tok(text[:e], add_special_tokens=False)["input_ids"]) > limit:
            break
        best = e
    if best:
        return text[:best]
    ids = tok(text, add_special_tokens=False)["input_ids"][:limit - 4]
    return tok.decode(ids).rsplit(" ", 1)[0]


def paraphrase(rows):
    import importlib.util  # scripts/gen_attacks.py (python -I does not put scripts/ on sys.path)
    spec = importlib.util.spec_from_file_location("gen_attacks", os.path.join(ROOT, "scripts", "gen_attacks.py"))
    ga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ga)
    PARA, Chat, rewrite_pieces = ga.PARA, ga.Chat, ga.rewrite_pieces
    os.makedirs(os.path.dirname(PARA_RAW), exist_ok=True)
    have = set()
    if os.path.exists(PARA_RAW):
        have = {json.loads(l)["id"] for l in open(PARA_RAW, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["label"] == 1 and r["id"] not in have]
    print(f"paraphrase: {len(todo)} AI training rows to do ({len(have)} done)", flush=True)
    if not todo:
        return
    chat = Chat(os.path.join(ROOT, "models", "qwen3-4b"), batch=48)
    for c0 in range(0, len(todo), 480):
        part = todo[c0:c0 + 480]
        outs, failed = rewrite_pieces(chat, [r["text"] for r in part], [PARA], seed=h("aug_para") % 100000 + c0)
        with open(PARA_RAW, "a", encoding="utf-8") as fh:
            for r, o, f in zip(part, outs, failed):
                fh.write(json.dumps({"id": r["id"], "text": None if f else o}, ensure_ascii=False) + "\n")
        print(f"  paraphrase {c0 + len(part)}/{len(todo)}", flush=True)


def build(rows):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "models", "qwen3-0.6b"))
    para = {}
    if os.path.exists(PARA_RAW):
        for line in open(PARA_RAW, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                para[r["id"]] = r["text"]
    out, stats = [], {}
    for r in rows:
        for a in ATTACKS_USED:
            if a == "para_qwen4b":
                if r["label"] != 1 or not para.get(r["id"]):
                    continue
                text = para[r["id"]]
            else:
                text = ATTACKS[a](r["text"], random.Random(h(f"{a}:{r['id']}")))
            text = fit_limit(normalize(text)[0], tok)
            if not text.strip() or text == r["text"]:
                continue
            out.append({**{k: r[k] for k in ("label", "split", "source", "subset", "group", "generator", "domain",
                                             "variant")},
                        "id": f"aug:{a}:{r['id']}", "text": text,
                        "meta": {**r["meta"], "aug_of": r["id"], "attack": a}})
            stats[(a, r["label"])] = stats.get((a, r["label"]), 0) + 1
    write_jsonl(OUT, out)
    print(f"wrote {OUT}: {len(out)} rows", {f"{a}/{l}": n for (a, l), n in sorted(stats.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paraphrase", action="store_true")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    rows = training_rows()
    print(f"{len(rows)} training rows", flush=True)
    if args.paraphrase:
        paraphrase(rows)
    if args.build:
        build(rows)


if __name__ == "__main__":
    main()

"""The splice evaluation set and corpus_essays (REBUILD.md §6.3, FACTS §2.3, decision 003 §5 and §7).

1. Splice set (evaluation only): 200 OUTFOX essays in which a contiguous block of about 40% of the human essay's
   sentences is replaced by consecutive sentences of the ChatGPT essay for the same essay id. Written first,
   because OUTFOX essays it uses are moved to test in corpus_essays.
2. corpus_essays: PERSUADE 2.0 via DAIGT and OUTFOX, ELLIPSE, and the AI essays of DAIGT, OUTFOX and GEDE.
   - Quotas per source and label, stratified by (generator, subset, variant) (decision 003 §3).
   - Splits: DAIGT and ELLIPSE by h(raw text[:200]) % 4 == 0 -> test; OUTFOX essay ids and GEDE question ids
     as grouped units, h(group) % 4 == 0 -> test.
   - Filters: no row shares text (>= 5 shared 8-word shingles) with a row of a corpus listed before
     corpus_essays, or with an essay already taken (a PERSUADE essay can sit in DAIGT and OUTFOX); OUTFOX essays
     of the splice set move to test; GEDE comparison-set question groups (dataset/mixed_dataset_ids.txt) move to
     test; no GEDE test row from a question with training rows; groups never straddle splits.
   - Placeholders filled consistently (corpus.essays.fill_placeholders, seed h(raw text[:200])).
   - One random chunk per essay (random.Random(h(id))); output shuffled with random.Random(1234), written
     atomically.

  .venv/bin/python -I scripts/build_essays.py [--dry-run]
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

from corpus import loaders
from corpus.build import MIN_WORDS, dedup_key, doc_chunks, pick_chunk, read_jsonl, strata, tokenizer, write_jsonl
from corpus.corpora import PROCESSED, before, path
from corpus.essays import fill_placeholders
from detector.chunking import sentence_spans
from detector.textutil import Index, h, shingles

OUT = os.environ.get("ESSAYS_OUT", path("corpus_essays"))
SPLICE = os.path.join(PROCESSED, "splice_eval.jsonl")
SPLICE_IDS = os.path.join(PROCESSED, "eval_splice_ids.json")
# (loader, label) -> quota (decision 003 §3; the first build: DAIGT 1,275 / 627, OUTFOX 518 / 1,121, ELLIPSE 1,500,
# GEDE 990 AI here plus about 1,040 GEDE rows in its general corpus)
QUOTAS = {("daigt", 0): 1500, ("daigt", 1): 800, ("outfox", 0): 600, ("outfox", 1): 1400, ("ellipse", 0): 2000,
          ("gede", 0): 230, ("gede", 1): 1200, ("gede", -1): 60}
N_SPLICE, SPLICE_SHARE = 200, 0.4


def fill(d):
    text, n = fill_placeholders(d["text"], h(d["text"][:200]))
    return text, n


def build_splice(earlier_idx, tok):
    """200 spliced OUTFOX essays (decision 003 §7)."""
    hum, gpt = {}, {}
    for d in loaders.load("outfox"):
        if d["variant"] != "plain":
            continue
        if d["label"] == 0:
            hum.setdefault(d["group"], d)
        elif d["generator"].startswith("gpt-3.5"):
            gpt.setdefault(d["group"], d)
    ids = sorted((g for g in hum if g in gpt), key=lambda g: (h(g), g))
    out = []
    for g in ids:
        if len(out) >= N_SPLICE:
            break
        ht, _ = fill(hum[g])
        at, _ = fill(gpt[g])
        if earlier_idx.hits(ht) or earlier_idx.hits(at):
            continue
        hs = sentence_spans(ht)
        as_ = sentence_spans(at)
        if len(hs) < 6 or len(as_) < 3:
            continue
        rng = random.Random(h(g))
        k = max(2, round(SPLICE_SHARE * len(hs)))
        k = min(k, len(as_))
        i0 = rng.randrange(len(hs) - k + 1)
        j0 = rng.randrange(len(as_) - k + 1)
        ins = " ".join(at[a:b] for a, b, _ in as_[j0:j0 + k])
        start, end = hs[i0][0], hs[i0 + k - 1][1]
        text = ht[:start] + ins + ht[end:]
        if len(text.split()) < 150:
            continue
        out.append({"id": f"splice:{g.split(':', 1)[-1]}", "text": text, "label": -1, "split": "mixed",
                    "source": "OUTFOX", "subset": "splice", "group": f"OUTFOX:{g}", "generator": gpt[g]["generator"],
                    "domain": "essay", "variant": "mixed_spans",
                    "meta": {"essay_group": f"outfox:{g}", "ai_spans": [[start, start + len(ins)]],
                             "n_sentences_human": len(hs), "n_sentences_replaced": k,
                             "human_doc": hum[g]["doc_id"], "ai_doc": gpt[g]["doc_id"]}})
    write_jsonl(SPLICE, out)
    if not os.path.exists(SPLICE_IDS):
        json.dump([r["id"] for r in out], open(SPLICE_IDS, "w"), indent=0)
    print(f"splice: {len(out)} essays", flush=True)
    return {r["meta"]["essay_group"] for r in out}


def split_of(d):
    if d["loader"] in ("daigt", "ellipse"):
        return "test" if h(d["text"][:200]) % 4 == 0 else "train"
    return "test" if h(f"{d['loader']}:{d['group']}") % 4 == 0 else "train"


def essay_group(d):
    if d["loader"] == "outfox":
        return f"outfox:{d['group']}"
    if d["loader"] == "gede":
        return f"gede:{d['group']}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    tok = tokenizer()
    # every row of the corpora before corpus_essays, indexed by shingles; their dedup keys
    earlier, seen = Index(min_shared=5), {}
    n_earlier = 0
    for p in before("corpus_essays"):
        for r in read_jsonl(p):
            earlier.add(r["id"], r["text"])
            seen.setdefault(r["meta"].get("dedup_key"), r["id"])
            n_earlier += 1
    print(f"indexed {n_earlier} rows of earlier corpora", flush=True)
    splice_groups = build_splice(earlier, tok)
    taken = Index(min_shared=5)
    rows, skipped = [], Counter()
    for loader in ("daigt", "outfox", "ellipse", "gede"):
        docs = [d for d in loaders.load(loader) if d["lang"] == "en"]
        for lab in (0, 1, -1):
            quota = QUOTAS.get((loader, lab), 0)
            if not quota:
                continue
            lists = [list(v) for v in strata([d for d in docs if d["label"] == lab]).values()]
            pos, n = [0] * len(lists), 0
            while n < quota:
                progressed = False
                for j, lst in enumerate(lists):
                    while pos[j] < len(lst):
                        d = lst[pos[j]]
                        pos[j] += 1
                        r = make_essay_row(d, lab, tok, earlier, taken, seen, skipped)
                        if r is not None:
                            rows.append(r)
                            n += 1
                            progressed = True
                            break
                    if n >= quota:
                        break
                if not progressed:
                    break
            print(f"{loader} label {lab}: {n} of quota {quota}", flush=True)
    # post-selection moves
    for r in rows:
        g = r["meta"].get("essay_group")
        if r["split"] == "train" and g in splice_groups:
            r["split"] = "test"
            r["meta"]["moved_to_test"] = "OUTFOX essay used by the splice evaluation set"
    cmp_groups = {r["meta"]["essay_group"] for r in rows if r["meta"].get("in_mixed_dataset")}
    gede_all = {}
    for d in loaders.load("gede"):
        if d["meta"].get("in_mixed_dataset"):
            cmp_groups.add(f"gede:{d['group']}")
    for r in rows:
        g = r["meta"].get("essay_group")
        if r["split"] == "train" and g in cmp_groups:
            r["split"] = "test"
            r["meta"]["moved_to_test"] = "question group of the GEDE comparison set (dataset/mixed_dataset_ids.txt)"
    # a moved group moves whole: every row of a group with a moved row goes to test
    moved = {r["meta"]["essay_group"] for r in rows if r["meta"].get("moved_to_test")}
    for r in rows:
        if r["split"] == "train" and r["meta"].get("essay_group") in moved:
            r["split"] = "test"
            r["meta"]["moved_to_test"] = "group moved to test"
    gs = defaultdict(set)
    for r in rows:
        if r["meta"].get("essay_group") and r["split"] != "mixed":
            gs[r["meta"]["essay_group"]].add(r["split"])
    bad = [g for g, s in gs.items() if len(s) > 1]
    assert not bad, bad[:10]
    del gede_all
    c = Counter((r["split"], r["source"], r["label"]) for r in rows)
    for k, v in sorted(c.items(), key=str):
        print(k, v)
    print("total", len(rows), dict(Counter((r["split"], r["label"]) for r in rows)), "skipped", dict(skipped))
    if not args.dry_run:
        random.Random(1234).shuffle(rows)
        write_jsonl(OUT, rows)
        rep = {"rows": len(rows), "by_split_source_label": sorted([[*k, v] for k, v in c.items()], key=str),
               "skipped": dict(skipped), "splice_essays": len(splice_groups), "earlier_rows_indexed": n_earlier}
        with open(os.path.join(PROCESSED, "report_corpus_essays.json"), "w") as fh:
            json.dump(rep, fh, indent=1)


def make_essay_row(d, lab, tok, earlier, taken, seen, skipped):
    text, n_tok = fill(d)
    norm, flags, chunks = doc_chunks(text, tok)
    if not chunks:
        skipped["too short"] += 1
        return None
    key = dedup_key(norm)
    if key in seen:
        skipped["duplicate"] += 1
        return None
    if earlier.hits(norm):
        skipped["shares text with an earlier corpus"] += 1
        return None
    if taken.hits(norm):
        skipped["shares text with an essay already taken"] += 1
        return None
    rid = f"{d['source']}:{d['doc_id']}"
    i, ch = pick_chunk(rid, chunks)
    if ch is None:
        skipped["too short"] += 1
        return None
    seen[key] = rid
    taken.add(rid, norm)
    g = essay_group(d)
    meta = dict(d.get("meta") or {})
    meta.update(loader=d["loader"], doc_id=d["doc_id"], family=d["family"], essay_group=g,
                placeholders_replaced=n_tok, full_words=len(norm.split()), n_chunks=len(chunks), chunk_index=i,
                dedup_key=key)
    split = "mixed" if lab == -1 else split_of(d)
    return {"id": rid, "text": ch, "label": lab, "split": split, "source": d["source"], "subset": d["subset"],
            "group": d["source"] if g is None else f"{d['source']}:{g}", "generator": d["generator"],
            "domain": "essay", "variant": d["variant"], "meta": meta}


if __name__ == "__main__":
    main()

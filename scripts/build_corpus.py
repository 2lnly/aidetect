"""Build corpus_public and corpus_frontier from the raw-dataset loaders (decision 003).

  .venv/bin/python -I scripts/build_corpus.py --corpus public
  .venv/bin/python -I scripts/build_corpus.py --corpus frontier

Writes data/processed/corpus_<name>.jsonl (ignored) and data/processed/report_corpus_<name>.json (committed):
counts by source, split and label, duplicates dropped, and label conflicts between duplicates.
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict

from corpus import loaders
from corpus.build import make_row, read_jsonl, select, split_by_unit, tokenizer, write_jsonl
from corpus.corpora import FRONTIER, PUBLIC, before, path
from detector.textutil import h

HUMANIZER_HELDOUT_TOOLS = 5  # decision 003 §2 (the first build held out 5 of 17 tools)


def seen_keys(corpus):
    seen = {}
    for p in before(corpus):
        for r in read_jsonl(p):
            k = r["meta"].get("dedup_key")
            if k is not None and k not in seen:
                seen[k] = (r["id"], r["label"])
    return seen


def humanizer_rows(docs, tok, seen, dups):
    """HumanizerBench: tools sorted by h(name); the last 5 (or 30%) held out with every source sample they touch;
    raw outputs and seen tools train (520) with a seen-tool in-distribution test split (200)."""
    tools = sorted({d["meta"].get("tool") for d in docs if d["meta"].get("tool")}, key=lambda t: (h(t), t))
    n_out = HUMANIZER_HELDOUT_TOOLS if len(tools) == 17 else max(1, round(0.3 * len(tools)))
    held = set(tools[-n_out:])
    held_groups = {d["group"] for d in docs if d["meta"].get("tool") in held}
    heldout = [d for d in docs if d["meta"].get("tool") in held and d["label"] == 1]
    rest = [d for d in docs if d["group"] not in held_groups and d["label"] == 1]
    rows = select(heldout, 10 ** 9, lambda d: make_row(d, "test", tok, seen, dups))
    for r in rows:
        r["group"] = "frontier:HumanizerBench"  # held-out family, separate from the seen tools'
    seen_rows = select(rest, 720, lambda d: make_row(d, "train", tok, seen, dups))
    # seen-tool in-distribution test: 200 rows, whole source groups by h(group)
    groups = sorted({r["group"] for r in seen_rows}, key=lambda g: (h(g), g))
    test_groups, n = set(), 0
    for g in groups:
        if n >= 200:
            break
        k = sum(r["group"] == g for r in seen_rows)
        test_groups.add(g)
        n += k
    for r in seen_rows:
        if r["group"] in test_groups:
            r["split"] = "test"
        r["group"] = "frontier:HumanizerBench:seen:" + r["group"].split(":", 2)[-1]
    info = {"tools": tools, "heldout_tools": sorted(held), "heldout_rows": len(rows),
            "seen_train": sum(r["split"] == "train" for r in seen_rows),
            "seen_test": sum(r["split"] == "test" for r in seen_rows)}
    return rows + seen_rows, info


def build(corpus, table):
    tok = tokenizer()
    seen = seen_keys(corpus)
    rows, dups, info = [], [], {}
    for loader, role, hcap, acap, mcap, skip in table:
        t0 = time.time()
        docs = [d for d in loaders.load(loader) if d["lang"] == "en" and d["subset"] not in skip]
        n_before = len(rows)
        if role == "humanizer":
            new, info[loader] = humanizer_rows(docs, tok, seen, dups)
            rows += new
        else:
            def split_of(d, role=role):
                return {"heldout": "test", "train": "train"}.get(role) or split_by_unit(d, 8)
            for lab, cap in ((0, hcap), (1, acap)):
                rows += select([d for d in docs if d["label"] == lab], cap,
                               lambda d: make_row(d, split_of(d), tok, seen, dups))
            rows += select([d for d in docs if d["label"] == -1], mcap,
                           lambda d: make_row(d, "mixed", tok, seen, dups))
        c = Counter((r["split"], r["label"]) for r in rows[n_before:])
        print(f"{loader:16s} {len(docs):7d} docs -> {len(rows) - n_before:5d} rows {dict(sorted(c.items()))} "
              f"({time.time() - t0:.0f}s)", flush=True)
    # a group must not straddle train and test
    gs = defaultdict(set)
    for r in rows:
        if r["split"] in ("train", "test"):
            gs[r["group"]].add(r["split"])
    bad = [g for g, s in gs.items() if len(s) > 1]
    assert not bad, bad[:10]
    ids = Counter(r["id"] for r in rows)
    assert max(ids.values()) == 1, [k for k, v in ids.items() if v > 1][:5]
    write_jsonl(path(corpus), rows)
    conflicts = [(a, b, la) for a, (b, lb), la in [(x[0], x[1], x[2]) for x in dups] if la != lb]
    rep = {"corpus": corpus, "rows": len(rows),
           "by_source_split_label": sorted([[*k, v] for k, v in Counter(
               (r["meta"]["loader"], r["source"], r["split"], r["label"]) for r in rows).items()], key=str),
           "duplicates_dropped": len(dups), "duplicate_label_conflicts": len(conflicts),
           "duplicate_label_conflict_examples": conflicts[:50], "special": info}
    with open(os.path.join(os.path.dirname(path(corpus)), f"report_{corpus}.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(f"{corpus}: {len(rows)} rows, {len(dups)} duplicates dropped ({len(conflicts)} with another label)")
    print(dict(sorted(Counter((r["split"], r["label"]) for r in rows).items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["public", "frontier"], required=True)
    ap.add_argument("--only", default="", help="debug: comma-separated loaders (output not written)")
    args = ap.parse_args()
    table = PUBLIC if args.corpus == "public" else FRONTIER
    if args.only:
        table = [t for t in table if t[0] in args.only.split(",")]
    build(f"corpus_{args.corpus}" if not args.only else f"debug_{args.corpus}", table)


if __name__ == "__main__":
    main()

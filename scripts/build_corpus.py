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

HUMANIZER_TOOL_SHARE, HUMANIZER_SAMPLE_SHARE = 0.30, 0.25  # decision 003 §2


def seen_keys(corpus):
    seen = {}
    for p in before(corpus):
        for r in read_jsonl(p):
            k = r["meta"].get("dedup_key")
            if k is not None and k not in seen:
                seen[k] = (r["id"], r["label"])
    return seen


def humanizer_rows(docs, tok, seen, dups):
    """HumanizerBench (decision 003 §2): the last 30% of tools by h(name) and the last 25% of source samples by
    h(sample) are held out; held-out rows are held-out tools' outputs on held-out samples (cap 120); training rows
    are raw outputs and seen tools' outputs on the other samples (cap 720), with whole sample groups of about 200
    rows as the seen-tool in-distribution test split."""
    tools = sorted({d["meta"].get("tool") for d in docs if d["meta"].get("tool")}, key=lambda t: (h(t), t))
    held_tools = set(tools[-max(1, round(HUMANIZER_TOOL_SHARE * len(tools))):])
    samples = sorted({d["group"] for d in docs}, key=lambda g: (h(g), g))
    held_samples = set(samples[-max(1, round(HUMANIZER_SAMPLE_SHARE * len(samples))):])
    heldout = [d for d in docs if d["label"] == 1 and d["group"] in held_samples and d["meta"].get("tool") in held_tools]
    rest = [d for d in docs if d["label"] == 1 and d["group"] not in held_samples
            and d["meta"].get("tool") not in held_tools]
    rows = select(heldout, 120, lambda d: make_row(d, "test", tok, seen, dups))
    for r in rows:
        r["meta"]["family"] = "frontier:HumanizerBench"  # held-out family, separate from the seen tools'
    seen_rows = select(rest, 720, lambda d: make_row(d, "train", tok, seen, dups))
    groups = sorted({r["group"] for r in seen_rows}, key=lambda g: (h(g), g))
    test_groups, n = set(), 0
    for g in groups:
        if n >= 200:
            break
        test_groups.add(g)
        n += sum(r["group"] == g for r in seen_rows)
    for r in seen_rows:
        if r["group"] in test_groups:
            r["split"] = "test"
        r["meta"]["family"] = "frontier:HumanizerBench:seen"
        r["group"] = "frontier:HumanizerBench:seen:" + r["group"][len("frontier:HumanizerBench:"):]
    info = {"tools": tools, "heldout_tools": sorted(held_tools), "n_samples": len(samples),
            "heldout_samples": len(held_samples), "heldout_rows": len(rows),
            "seen_train": sum(r["split"] == "train" for r in seen_rows),
            "seen_test": sum(r["split"] == "test" for r in seen_rows)}
    return rows + seen_rows, info


def build(corpus, table, out=None):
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
        # ungrouped documents carry the bare family name as their group and are split one by one
        if r["split"] in ("train", "test") and r["group"] != r["meta"]["family"]:
            gs[r["group"]].add(r["split"])
    bad = [g for g, s in gs.items() if len(s) > 1]
    assert not bad, bad[:10]
    ids = Counter(r["id"] for r in rows)
    assert max(ids.values()) == 1, [k for k, v in ids.items() if v > 1][:5]
    out = out or path(corpus)
    write_jsonl(out, rows)
    conflicts = [(a, b, la) for a, (b, lb), la in [(x[0], x[1], x[2]) for x in dups] if la != lb]
    rep = {"corpus": corpus, "rows": len(rows),
           "by_source_split_label": sorted([[*k, v] for k, v in Counter(
               (r["meta"]["loader"], r["source"], r["split"], r["label"]) for r in rows).items()], key=str),
           "duplicates_dropped": len(dups), "duplicate_label_conflicts": len(conflicts),
           "duplicate_label_conflict_examples": conflicts[:50], "special": info}
    with open(os.path.join(os.path.dirname(out), f"report_{os.path.basename(out)[:-6]}.json"), "w") as fh:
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
    corpus = f"corpus_{args.corpus}"
    build(corpus, table, path(corpus).replace("corpus_", "debug_") if args.only else None)


if __name__ == "__main__":
    main()

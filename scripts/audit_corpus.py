"""Data audit before training (REBUILD.md §6.2, FACTS §2.7, decision 003 §6). Text only: no score is looked at.

Checks over every existing corpus:
1. Verbatim-human AI rows: an AI row sharing >= 50% of its 8-word shingles with a human row -> excluded
   (e.g. a "continuation" whose stored chunk is mostly the human prefix, or a mislabelled human text).
2. Chunk artefacts: a row whose text is not one of the chunks of its own document when cut again -> excluded
   (needs the loaders; `--rechunk`).
3. Train/test overlap: a test or mixed row sharing >= 10 shingles, or >= 20% of its shingles, with a training row
   of another group -> excluded from evaluation (training rows are left as they are).
4. Duplicates across corpora with different labels (from the build reports) -> both excluded.
5. CV-family merges: two training families whose human rows share text (>= 5% of one family's human rows have
   >= 5 shared shingles with the other's human rows) are merged into one CV family, transitively.
6. Manual exclusions (data/processed/manual_exclusions.json, one reason per row) are applied as they are.
7. Training rows that copy an evaluation document (>= 50% of the row's shingles in one document of a frozen
   evaluation set, data/processed/eval_*_ids.json) -> excluded (decision 006).

Writes data/processed/audit.json: {"exclude": [ids], "exclude_reasons": {id: reason}, "cv_merges": {family:
merged family}, "stats": ...}.

  .venv/bin/python -I scripts/audit_corpus.py [--rechunk]
"""
import argparse
import json
import os
from collections import Counter, defaultdict

from corpus.build import read_jsonl
from corpus.corpora import PROCESSED, existing
from detector.textutil import shingles

AUDIT = os.path.join(PROCESSED, "audit.json")
MANUAL = os.path.join(PROCESSED, "manual_exclusions.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rechunk", action="store_true", help="re-cut every document and check the stored chunk")
    args = ap.parse_args()
    rows = []
    for p in existing():
        for r in read_jsonl(p):
            r["_corpus"] = os.path.basename(p)[:-6]
            rows.append(r)
    print(f"{len(rows)} rows in {len(existing())} corpora", flush=True)
    sh = [shingles(r["text"]) for r in rows]
    post = defaultdict(list)
    for i, s in enumerate(sh):
        for x in s:
            post[x].append(i)
    excl, why = set(), {}

    def exclude(i, reason):
        rid = rows[i]["id"]
        if rid not in excl:
            excl.add(rid)
            why[rid] = reason

    def shared(i):
        c = Counter()
        for x in sh[i]:
            for j in post[x]:
                if j != i:
                    c[j] += 1
        return c

    stats = Counter()
    fam = [r["meta"].get("family", r["source"]) for r in rows]
    human_pair = defaultdict(Counter)  # family -> other family -> number of its human rows sharing >= 5 shingles
    for i, r in enumerate(rows):
        if not sh[i]:
            continue
        c = shared(i)
        n = len(sh[i])
        # 1. verbatim-human AI rows (mixed rows are human text edited by AI and share text with their originals by
        #    definition, so only AI-labelled rows are checked)
        if r["label"] == 1:
            for j, k in c.items():
                if rows[j]["label"] == 0 and k >= 0.5 * n:
                    exclude(i, f"shares {k}/{n} shingles with human row {rows[j]['id']}")
                    stats["verbatim_human_ai"] += 1
                    break
        # 3. train/test overlap
        if r["split"] in ("test", "mixed"):
            for j, k in c.items():
                if rows[j]["split"] == "train" and rows[j]["group"] != r["group"] and (k >= 10 or k >= 0.2 * n):
                    exclude(i, f"{r['split']} row shares {k}/{n} shingles with training row {rows[j]['id']}")
                    stats["test_train_overlap"] += 1
                    break
        # 5. shared human sources between training families
        if r["label"] == 0 and r["split"] == "train":
            others = {fam[j] for j, k in c.items() if k >= 5 and rows[j]["label"] == 0 and rows[j]["split"] == "train"
                      and fam[j] != fam[i]}
            for f in others:
                human_pair[fam[i]][f] += 1
    n_human = Counter(f for f, r in zip(fam, rows) if r["label"] == 0 and r["split"] == "train")
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    merges = []
    for f, cnt in human_pair.items():
        for g, k in cnt.items():
            if k >= 0.05 * n_human[f]:
                a, b = find(f), find(g)
                if a != b:
                    parent[max(a, b)] = min(a, b)
                merges.append([f, g, k, n_human[f]])
    families = sorted(set(fam))
    cv_merges = {f: find(f) for f in families if find(f) != f}
    # 4. label conflicts between duplicates (recorded by the builders)
    for p in os.listdir(PROCESSED):
        if p.startswith("report_corpus_") and p.endswith(".json"):
            rep = json.load(open(os.path.join(PROCESSED, p)))
            for a, b, _ in rep.get("duplicate_label_conflict_examples", []):
                why.setdefault(b, f"duplicate of {a} with another label")
                excl.add(b)
                stats["duplicate_label_conflict"] += 1
    # 2. chunk artefacts
    if args.rechunk:
        from corpus import loaders
        from corpus.build import doc_chunks, row_id, tokenizer
        tok = tokenizer()
        by_loader = defaultdict(dict)
        for i, r in enumerate(rows):
            if r["meta"].get("loader") and r["_corpus"] in ("corpus_public", "corpus_frontier"):
                by_loader[r["meta"]["loader"]][r["id"]] = i
        for name, want in by_loader.items():
            for d in loaders.load(name):
                rid = row_id(d["source"], d["loader"], d["doc_id"])
                if rid in want:
                    i = want[rid]
                    _, _, ch = doc_chunks(d["text"], tok)
                    if rows[i]["text"] not in ch:
                        exclude(i, "stored chunk is not a chunk of its document when re-cut")
                        stats["chunk_artefact"] += 1
    # 6. manual exclusions
    if os.path.exists(MANUAL):
        for rid, reason in json.load(open(MANUAL)).items():
            excl.add(rid)
            why[rid] = f"manual: {reason}"
            stats["manual"] += 1
    # 7. training rows that copy an evaluation document (decision 006)
    import glob
    from corpus.evalsets import load_set
    epost, eids = defaultdict(set), []
    for p in sorted(glob.glob(os.path.join(PROCESSED, "eval_*_ids.json"))):
        for did, text, _ in load_set(os.path.basename(p)[len("eval_"):-len("_ids.json")]):
            for x in shingles(text):
                epost[x].add(len(eids))
            eids.append(did)
    for i, r in enumerate(rows):
        if r["split"] == "train" and sh[i]:
            c = Counter(k for x in sh[i] for k in epost.get(x, ()))
            if c:
                e, k = c.most_common(1)[0]
                n = len(sh[i])
                if k >= 0.5 * n:
                    exclude(i, f"training row has {k}/{n} of its shingles in evaluation document {eids[e]}")
                    stats["copies_eval_document"] += 1
    out = {"exclude": sorted(excl), "exclude_reasons": dict(sorted(why.items())), "cv_merges": cv_merges,
           "merge_evidence": sorted(merges), "stats": dict(stats), "rows": len(rows),
           "excluded_by_split_label": sorted([[*k, v] for k, v in Counter(
               (r["split"], r["label"]) for r in rows if r["id"] in excl).items()], key=str)}
    with open(AUDIT + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(AUDIT + ".tmp", AUDIT)
    print(json.dumps({k: out[k] for k in ("stats", "cv_merges", "excluded_by_split_label")}, indent=1))


if __name__ == "__main__":
    main()

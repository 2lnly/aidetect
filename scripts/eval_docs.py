"""Score an evaluation-only document set with a bundle (REBUILD.md §8).

  .venv/bin/python -I scripts/eval_docs.py --set persuade [--bundle bundle]        (one set per run)

- Documents come from the frozen set (corpus.evalsets.load_set) and are scored whole through the production path
  (AIDetector.analyze_many; the splice set also through analyze with sentences).
- Contamination (REBUILD.md §8.3): for each document, the 8-word shingles it shares with any training row (max over
  rows, and share of its shingles); metrics are also recomputed without documents sharing >= 3 shingles.
- Cache: results/docs_eval/<set>__<fingerprint>.json (per-document results keyed by id with the sha256 of the
  scored text; a cache of another bundle is never read).
- Summary: results/eval/<set>__<fingerprint>.json (committed): AUROC, flagged shares per tier at the default and
  school_essay thresholds with Wilson intervals, by label and by group (generator / subset).
"""
import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from corpus.build import read_jsonl
from corpus.corpora import ROOT, existing
from corpus.evalsets import load_set
from detector.textutil import sha256, shingles

TIERS = ("very likely AI-generated", "likely AI-generated", "possibly AI-generated / AI-assisted")
AUDIT = os.path.join(ROOT, "data", "processed", "audit.json")


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def flagged(verdict, tier):
    """'very likely' counts in 'likely', both in 'possibly' (FACTS conventions)."""
    k = TIERS.index(tier)
    return verdict in TIERS[:k + 1]


def training_index():
    excl = set(json.load(open(AUDIT))["exclude"]) if os.path.exists(AUDIT) else set()
    post, sizes = defaultdict(list), []
    for p in existing():
        for r in read_jsonl(p):
            if r["split"] != "train" or r["id"] in excl:
                continue
            sh = shingles(r["text"])
            j = len(sizes)
            sizes.append(len(sh))
            for x in sh:
                post[x].append(j)
    return post


def contamination(text, post):
    sh = shingles(text)
    c = Counter()
    for x in sh:
        for j in post.get(x, ()):
            c[j] += 1
    mx = max(c.values(), default=0)
    union = sum(1 for x in sh if x in post)
    return {"max_shared": mx, "rows_ge3": sum(v >= 3 for v in c.values()), "rows_ge10": sum(v >= 10 for v in c.values()),
            "share_in_training": union / max(len(sh), 1)}


def summarize(docs, profiles):
    out = {}
    scored = {i: d for i, d in docs.items() if d.get("logit") is not None}
    for label in (0, 1, -1, -2):
        ds = [d for d in scored.values() if d["label"] == label]
        if not ds:
            continue
        lab = {0: "human", 1: "ai", -1: "mixed", -2: "unknown"}[label]
        out[lab] = {"n_scored": len(ds), "n_abstained": sum(1 for d in docs.values() if d["label"] == label
                                                            and d.get("logit") is None)}
        for p in profiles:
            for tier, name in zip(TIERS, ("very_likely", "likely", "possibly")):
                k = sum(flagged(d[f"verdict_{p}"], tier) for d in ds)
                out[lab][f"{p}_{name}"] = {"k": k, "rate": k / len(ds), "wilson95": wilson(k, len(ds))}
    y = [d["label"] for d in scored.values() if d["label"] in (0, 1)]
    s = [d["logit"] for d in scored.values() if d["label"] in (0, 1)]
    if len(set(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--bundle", default=os.path.join(ROOT, "bundle"))
    ap.add_argument("--group-keys", default="generator,subset,essay_set,prompt_name,batch,population,doc_type,attack,base_set,level")
    args = ap.parse_args()
    from detector.api import AIDetector
    t0 = time.time()
    det = AIDetector(args.bundle)
    fp = det.fingerprint
    items = list(load_set(args.set))
    cache_p = os.path.join(ROOT, "results", "docs_eval", f"{args.set}__{fp}.json")
    cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {"fingerprint": fp, "docs": {}}
    assert cache["fingerprint"] == fp, "cache from another bundle"
    todo = [(i, t, m) for i, t, m in items if cache["docs"].get(i, {}).get("sha256") != sha256(t)]
    print(f"{args.set}: {len(items)} documents, {len(todo)} to score with bundle {fp}", flush=True)
    profiles = ("default", "school_essay") if "school_essay" in det.model.profiles() else ("default",)
    post = training_index()
    for b0 in range(0, len(todo), 200):
        part = todo[b0:b0 + 200]
        res = det.analyze_many([t for _, t, _ in part], profiles=[None if p == "default" else p for p in profiles])
        for (i, t, m), r in zip(part, res):
            cache["docs"][i] = {"sha256": sha256(t), "label": m["label"], **r,
                                "group": {k: m.get(k) for k in args.group_keys.split(",") if m.get(k) is not None},
                                "contamination": contamination(t, post)}
        os.makedirs(os.path.dirname(cache_p), exist_ok=True)
        with open(cache_p + ".tmp", "w") as fh:
            json.dump(cache, fh)
        os.replace(cache_p + ".tmp", cache_p)
        print(f"  {min(b0 + 200, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    docs = {i: cache["docs"][i] for i, _, _ in items}
    summary = {"set": args.set, "fingerprint": fp, "n": len(docs), "complete": len(docs) == len(items),
               "all": summarize(docs, profiles)}
    clean = {i: d for i, d in docs.items() if d["contamination"]["max_shared"] < 3}
    summary["contamination"] = {"docs_ge3": len(docs) - len(clean),
                                "docs_ge10": sum(d["contamination"]["max_shared"] >= 10 for d in docs.values()),
                                "docs_share_ge30pct": sum(d["contamination"]["share_in_training"] >= 0.3
                                                          for d in docs.values())}
    summary["clean"] = summarize(clean, profiles)
    groups = defaultdict(dict)
    for i, d in docs.items():
        for k, v in d["group"].items():
            groups[f"{k}={v}"][i] = d
    summary["by_group"] = {g: summarize(ds, profiles) for g, ds in sorted(groups.items()) if len(ds) >= 5}
    if args.set == "splice":
        summary["sentence_level"] = splice_sentences(det, items)
    os.makedirs(os.path.join(ROOT, "results", "eval"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "eval", f"{args.set}__{fp}.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    a = summary["all"]
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()
                                                              if kk in ("n_scored", "default_likely", "default_possibly")})
                      for k, v in a.items()}, default=str)[:1500])


def splice_sentences(det, items):
    """Sentence-level AUROC on the splice set: a sentence is AI when >= 80% of its words lie in the inserted span."""
    import re
    from detector.normalize import normalize
    ys, ss = [], []
    for i, t, m in items:
        a, b = m["ai_spans"][0]
        ins = set(re.findall(r"\w+", normalize(t[a:b])[0].lower()))
        r = det.analyze(t, sentences=True)
        for s in r["sentences"]:
            w = re.findall(r"\w+", s["text"].lower())
            if not w:
                continue
            ys.append(int(sum(x in ins for x in w) / len(w) >= 0.8))
            ss.append(s["prob_ai"])
    return {"n_sentences": len(ys), "n_ai": int(sum(ys)),
            "auroc": float(roc_auc_score(ys, ss)) if 0 < sum(ys) < len(ys) else None}


if __name__ == "__main__":
    main()

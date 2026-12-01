"""M6 audit of the reported bundle (REBUILD.md §8.8, FACTS §6): contamination, per-model detection, generalisation,
test-set reuse, models and tools. Reads cached results only; no model is loaded.

  .venv/bin/python -I scripts/audit_m6.py [--bundle bundle]

Inputs: the corpora and data/processed/audit.json, results/reports/{B_r1,B_r2,A_r1}.json and scores_*.csv,
results/eval/*__<fp>.json and results/docs_eval/*__<fp>.json, results/bench/baseline_*.json, git history.
Writes results/audit/m6__<fp>.json (every number below, keyed by claim id) and prints a summary. The claims and the
independent verifier's verdicts are written up in docs/AUDIT.md.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from corpus.build import read_jsonl
from corpus.corpora import CORPORA, ROOT, path
from corpus.evalsets import load_set
from detector.textutil import shingles

LIKELY = {"likely AI-generated", "very likely AI-generated"}
POSSIBLY = LIKELY | {"possibly AI-generated / AI-assisted"}
HUMANS_FOR = {"fewshot": "persuade", "asap_claude": "asap_human"}  # sets without humans: the human side used


def norm_model(g):
    """A comparable model name: lower case, no provider prefix, no date or snapshot suffix, version digits joined by
    dots (claude-3-5-sonnet-20241022 -> claude-3.5-sonnet; gpt-3.5-turbo-0613 -> gpt-3.5-turbo)."""
    g = (g or "unknown").lower().strip()
    g = g.split("/")[-1]
    g = re.sub(r"[-_](20\d\d[-_]?\d\d[-_]?\d\d|\d{4}|preview|latest)$", "", g)
    g = re.sub(r"[-_](20\d\d[-_]?\d\d[-_]?\d\d|\d{4}|preview|latest)$", "", g)
    g = re.sub(r"(\d)-(\d)", r"\1.\2", g)
    return g


VENDORS = [("claude", "Anthropic"), ("gpt", "OpenAI"), ("chatgpt", "OpenAI"), ("o1", "OpenAI"), ("o3", "OpenAI"),
           ("o4", "OpenAI"), ("davinci", "OpenAI"), ("gemini", "Google"), ("palm", "Google"), ("bard", "Google"),
           ("ulm", "Google"), ("llmit", "Google"), ("gemma", "Google"), ("llama", "Meta"), ("deepseek", "DeepSeek"),
           ("grok", "xAI"), ("glm", "Zhipu"), ("qwen", "Alibaba"), ("kimi", "Moonshot"), ("mistral", "Mistral"),
           ("mixtral", "Mistral")]


def vendor(g):
    g = (g or "").lower()
    for k, v in VENDORS:
        if k in g:
            return v
    return "other"


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    m = ~np.isnan(s)
    return None if len(set(y[m])) < 2 else float(roc_auc_score(y[m], s[m]))


def share(flags):
    return [float(np.mean(flags)) if flags else None, len(flags)]


def load_rows():
    excl = set(json.load(open(os.path.join(ROOT, "data", "processed", "audit.json")))["exclude"])
    rows = []
    for c in CORPORA:
        for r in read_jsonl(path(c)):
            if r["id"] not in excl:
                rows.append(r)
    return rows, excl


def train_index(rows):
    idx = defaultdict(set)
    for k, r in enumerate(rows):
        if r["split"] == "train":
            for s in shingles(r["text"]):
                idx[s].add(k)
    return idx


def max_shared(text, idx):
    sh = shingles(text)
    c = Counter(k for s in sh for k in idx.get(s, ()))
    return (c.most_common(1)[0][1] if c else 0), len(sh)


def scores_csv(tag):
    with open(os.path.join(ROOT, "results", "reports", f"scores_{tag}.csv")) as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------------------------- 1. contamination
def contamination(fp, rows, idx, thresholds):
    out = {"sets": {}}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "eval", f"*__{fp}.json"))):
        s = json.load(open(p))
        docs = json.load(open(os.path.join(ROOT, "results", "docs_eval", f"{s['set']}__{fp}.json")))["docs"]
        shares = [d["contamination"]["share_in_training"] for d in docs.values()]
        row = {"n": s["n"], **s["contamination"], "max_share_in_training": max(shares) if shares else None,
               "max_shared_shingles": max((d["contamination"]["max_shared"] for d in docs.values()), default=None)}
        for view in ("all", "clean"):
            v = s[view]
            row[view] = {"auroc": v.get("auroc"),
                         **{f"{lab}_likely": v[lab]["default_likely"]["rate"] for lab in ("human", "ai", "mixed")
                            if lab in v and v[lab]["n_scored"]},
                         **{f"{lab}_n": v[lab]["n_scored"] for lab in ("human", "ai", "mixed") if lab in v}}
        out["sets"][s["set"]] = row
    # held-out test rows (chunks) against training rows
    test = [r for r in rows if r["split"] == "test"]
    sh = {r["id"]: max_shared(r["text"], idx) for r in test}
    out["test_rows"] = {"n": len(test), "ge3": sum(1 for v in sh.values() if v[0] >= 3),
                        "ge10": sum(1 for v in sh.values() if v[0] >= 10),
                        "share_ge20pct": sum(1 for v in sh.values() if v[1] and v[0] / v[1] >= 0.2)}
    ho = [r for r in scores_csv("B_r1") if r["view"] == "held_out"]
    t1 = thresholds[0.01]
    for name, keep in (("all", lambda r: True), ("without_ge3", lambda r: sh.get(r["id"], (0, 0))[0] < 3)):
        sel = [r for r in ho if keep(r)]
        y = [int(r["label"]) for r in sel]
        s = [float(r["score"]) for r in sel]
        out["test_rows"][f"held_out_{name}"] = {
            "n": len(sel), "auroc": auroc(y, s),
            "tpr_likely": share([x > round(t1, 5) for x, l in zip(s, y) if l == 1]),
            "fpr_likely": share([x > round(t1, 5) for x, l in zip(s, y) if l == 0])}
    # group straddling: a splitting unit (a document group, not the family name an ungrouped document's row
    # carries) with rows in both train and test; the 3 red-team style-mimic texts held out by SPLITS.json are the
    # one documented exception and belong to an ungrouped batch
    gs = defaultdict(set)
    for r in rows:
        g = r["meta"].get("essay_group") or (r["group"] if r["group"] != r["meta"].get("family") else None)
        if g and r["split"] in ("train", "test"):
            gs[g].add(r["split"])
    out["groups_straddling"] = sorted(g for g, v in gs.items() if len(v) > 1)
    return out


# ----------------------------------------------------------------------------------------------- 2. per model
def per_model(fp, rows):
    train_by_model = Counter(norm_model(r["generator"]) for r in rows if r["split"] == "train" and r["label"] == 1)
    out = []
    caches = {os.path.basename(p).split("__")[0]: json.load(open(p))["docs"]
              for p in glob.glob(os.path.join(ROOT, "results", "docs_eval", f"*__{fp}.json"))}
    for set_name, docs in sorted(caches.items()):
        ai = defaultdict(list)
        for i, d in docs.items():
            if d["label"] == 1 and d.get("logit") is not None:
                ai[d["group"].get("generator") or "unknown"].append(d)
        if not ai:
            continue
        hum_docs = caches.get(HUMANS_FOR.get(set_name, set_name), {})
        hum = [d["logit"] for d in hum_docs.values() if d["label"] == 0 and d.get("logit") is not None]
        for g, ds in sorted(ai.items()):
            lg = [d["logit"] for d in ds]
            out.append({"set": set_name, "generator": g, "model": norm_model(g), "vendor": vendor(g), "n": len(ds),
                        "likely": share([d["verdict_default"] in LIKELY for d in ds]),
                        "possibly": share([d["verdict_default"] in POSSIBLY for d in ds]),
                        "auroc_vs_humans": auroc([0] * len(hum) + [1] * len(lg), hum + lg) if hum else None,
                        "n_humans": len(hum), "same_model_train_rows": train_by_model.get(norm_model(g), 0)})
    return out


# ----------------------------------------------------------------------------------------------- 3. generalisation
def generalisation(rows, thresholds_b, thresholds_a):
    gen = {r["id"]: r["generator"] for r in rows}
    out = {}
    b = scores_csv("B_r1")
    t1 = round(thresholds_b[0.01], 5)
    by = defaultdict(lambda: defaultdict(list))
    for r in b:
        if r["label"] == "1" and r["view"] in ("oof", "held_out"):
            by[vendor(gen.get(r["id"]))][r["view"]].append(float(r["score"]) > t1)
    out["likely_by_vendor_oof_vs_held_out"] = {v: {k: share(x) for k, x in d.items()} for v, d in sorted(by.items())}
    a = scores_csv("A_r1")
    ta = round(thresholds_a[0.01], 5)
    fam = defaultdict(dict)
    for tag, sc, t in (("A", a, ta), ("B", b, t1)):
        d = defaultdict(list)
        for r in sc:
            if r["view"] == "held_out":
                d[r["heldout_family"]].append((int(r["label"]), float(r["score"])))
        for f, v in d.items():
            fam[f][tag] = {"n": len(v), "auroc": auroc([l for l, _ in v], [s for _, s in v]),
                           "tpr_likely": share([s > t for l, s in v if l == 1]),
                           "fpr_likely": share([s > t for l, s in v if l == 0])}
    out["held_out_by_family_A_vs_B"] = dict(sorted(fam.items()))
    b2 = {r["id"] + r["view"]: r["score"] for r in scores_csv("B_r2")}
    out["B_r1_vs_B_r2_identical_scores"] = sum(1 for r in b if b2.get(r["id"] + r["view"]) == r["score"])
    out["B_r1_rows"] = len(b)
    return out


# ----------------------------------------------------------------------------------------------- 4. reuse
def reuse(fp):
    caches = Counter()
    for p in glob.glob(os.path.join(ROOT, "results", "docs_eval", "*.json")):
        s, f = os.path.basename(p)[:-5].split("__")
        caches[f] += 1
        assert json.load(open(p))["fingerprint"] == f, p
    reports = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "reports", "**", "*.json"), recursive=True)):
        r = json.load(open(p))
        if "views" in r:
            reports[os.path.relpath(p, ROOT)] = {"fingerprint": r.get("fingerprint"),
                                                 "held_out_auroc": r["views"]["held_out"].get("auroc")}

    def first_commit(p):
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h %cI", "--", p], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip().splitlines()
        return out[-1] if out else None
    commits = {p: first_commit(p) for p in ("docs/decisions/001-parity.md", "docs/decisions/005-raidar-news-labels.md",
                                            "results/reports/B_r1.json", "results/reports/A_r1.json",
                                            f"results/eval/bias__{fp}.json")}
    return {"doc_caches_by_fingerprint": dict(caches), "training_reports": reports, "first_commits": commits}


# ----------------------------------------------------------------------------------------------- 5. models, tools
def models_tools(bundle, fp):
    import pickle
    with open(os.path.join(bundle, "model.pkl"), "rb") as fh:
        m = pickle.load(fh)
    prov = {}
    with open(os.path.join(ROOT, "data", "raw", "_provenance.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["directory"].startswith("models/"):
                prov[r["directory"]] = {"url": r["url"], "revision": r["commit_or_version"], "licence": r["licence"]}
    base = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "bench", "baseline_*.json"))):
        d = json.load(open(p))
        base[os.path.basename(p)] = {"revision": d.get("revision"), "complete": d.get("complete"), "n": len(d["docs"])}
    lock = {}
    with open(os.path.join(ROOT, "requirements.lock.txt")) as fh:
        for line in fh:
            k = line.split("==")[0].strip().lower()
            if k in ("torch", "transformers", "lightgbm", "scikit-learn", "numpy"):
                lock[k] = line.strip()
    cfg = getattr(m, "scorer_config", None) or getattr(m, "config", None)
    return {"fingerprint": fp, "scorer_config": cfg if isinstance(cfg, (dict, str)) else str(cfg),
            "schema_version": getattr(m, "schema_version", None), "n_rounds": getattr(m, "n_rounds", None),
            "fold_rounds": getattr(m, "fold_rounds", None), "provenance": prov, "baselines": base, "lock": lock}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join(ROOT, "bundle"))
    args = ap.parse_args()
    fp = open(os.path.join(args.bundle, "fingerprint.txt")).read().strip()
    rep_b = json.load(open(os.path.join(ROOT, "results", "reports", "B_r1.json")))
    rep_a = json.load(open(os.path.join(ROOT, "results", "reports", "A_r1.json")))
    tb = {float(k): v for k, v in rep_b["thresholds"].items()}
    ta = {float(k): v for k, v in rep_a["thresholds"].items()}
    rows, excl = load_rows()
    idx = train_index(rows)
    res = {"fingerprint": fp, "n_rows": len(rows), "n_excluded": len(excl),
           "contamination": contamination(fp, rows, idx, tb), "per_model": per_model(fp, rows),
           "generalisation": generalisation(rows, tb, ta), "reuse": reuse(fp),
           "models_tools": models_tools(args.bundle, fp)}
    os.makedirs(os.path.join(ROOT, "results", "audit"), exist_ok=True)
    out = os.path.join(ROOT, "results", "audit", f"m6__{fp}.json")
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    os.replace(out + ".tmp", out)
    c = res["contamination"]
    print(f"wrote {out}")
    print("test rows:", c["test_rows"], "groups straddling:", c["groups_straddling"])
    for s, r in c["sets"].items():
        print(f"  {s}: ge3 {r['docs_ge3']} ge10 {r['docs_ge10']} max share {r['max_share_in_training']}")
    print("per-model rows:", len(res["per_model"]), "reuse:", res["reuse"]["doc_caches_by_fingerprint"])


if __name__ == "__main__":
    main()

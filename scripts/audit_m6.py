"""M6 audit of the reported bundle (REBUILD.md §8.8, FACTS §6): contamination, per-model detection, generalisation,
test-set reuse, models and tools. Reads cached results only; no model is loaded.

  .venv/bin/python -I scripts/audit_m6.py [--bundle bundle] [--audit data/processed/audit_B_r1.json] [--tag B_r1]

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


def load_rows(audit_path):
    excl = set(json.load(open(audit_path))["exclude"])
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


def eval_copies(rows):
    """Training rows with >= 50% of their shingles in one document of a frozen evaluation set."""
    epost, eids = defaultdict(set), []
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "processed", "eval_*_ids.json"))):
        for did, text, _ in load_set(os.path.basename(p)[len("eval_"):-len("_ids.json")]):
            for x in shingles(text):
                epost[x].add(len(eids))
            eids.append(did)
    hits = Counter()
    for r in rows:
        if r["split"] != "train":
            continue
        sh = shingles(r["text"])
        c = Counter(k for x in sh for k in epost.get(x, ()))
        if sh and c:
            e, k = c.most_common(1)[0]
            if k >= 0.5 * len(sh):
                hits[f"{r['source']} | {r['subset']} | label {r['label']} -> {eids[e].split(':')[0]}"] += 1
    return {"n_eval_docs": len(eids), "rows": sum(hits.values()), "by_source_and_set": dict(hits.most_common())}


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


def pc(r):
    return "–" if r is None or r[0] is None else f"{100 * r[0]:.1f}% (n {r[1]})"


def f3(x):
    return "–" if x is None else f"{x:.4f}"


def markdown(res):
    """The claims of docs/AUDIT.md, numbered for the independent verifier (C1, C2, ...)."""
    c, g, ru, mt = res["contamination"], res["generalisation"], res["reuse"], res["models_tools"]
    n = [0]

    def claim(title):
        n[0] += 1
        return [f"### C{n[0]}. {title}", ""]
    L = [f"## Claims (bundle `{res['fingerprint']}`, run {res['tag']}, data audit `{res['audit']}`)", "",
         f"Computed by `scripts/audit_m6.py` from cached results only ({res['n_rows']} corpus rows after the "
         f"{res['n_excluded']} audit exclusions). Numbers are in `results/audit/m6__{res['fingerprint']}.json`.", ""]
    L += ["## 1. Contamination", ""]
    L += claim("Evaluation documents sharing 8-word shingles with training rows")
    L += ["| set | docs | >= 3 shared | >= 10 shared | >= 30% of shingles | largest share in one row | "
          "AUROC all / clean | human 'likely' all / clean | AI 'likely' all / clean |", "|---|---|---|---|---|---|---|---|---|"]
    for s, r in c["sets"].items():
        a, cl = r["all"], r["clean"]
        L.append(f"| {s} | {r['n']} | {r['docs_ge3']} | {r['docs_ge10']} | {r['docs_share_ge30pct']} | "
                 f"{'–' if r['max_share_in_training'] is None else round(r['max_share_in_training'], 3)} | "
                 f"{f3(a.get('auroc'))} / {f3(cl.get('auroc'))} | "
                 f"{pc([a.get('human_likely'), a.get('human_n')]) if 'human_n' in a else '–'} / "
                 f"{pc([cl.get('human_likely'), cl.get('human_n')]) if 'human_n' in cl else '–'} | "
                 f"{pc([a.get('ai_likely'), a.get('ai_n')]) if 'ai_n' in a else '–'} / "
                 f"{pc([cl.get('ai_likely'), cl.get('ai_n')]) if 'ai_n' in cl else '–'} |")
    t = c["test_rows"]
    L += [""] + claim("Test rows (chunks) against training rows")
    L += [f"Of {t['n']} test rows, {t['ge3']} share >= 3 shingles with a training row, {t['ge10']} share >= 10 and "
          f"{t['share_ge20pct']} have >= 20% of their shingles in one training row.", ""]
    L += claim("Held-out view with and without test rows sharing >= 3 shingles")
    for k in ("held_out_all", "held_out_without_ge3"):
        v = t[k]
        L.append(f"- {k}: n {v['n']}, AUROC {f3(v['auroc'])}, 'likely' TPR {pc(v['tpr_likely'])}, "
                 f"FPR {pc(v['fpr_likely'])}")
    L += [""] + claim("Splitting units")
    L += [f"Splitting units with rows in both train and test: {len(c['groups_straddling'])} "
          f"{c['groups_straddling'] if c['groups_straddling'] else ''}".rstrip() + ".", ""]
    e = res["eval_copies_in_training"]
    L += claim("Training rows that copy an evaluation document (>= 50% of the row's shingles in one document)")
    L += [f"{e['rows']} training rows, against {e['n_eval_docs']} documents of the frozen evaluation sets:", ""]
    L += [f"- {k}: {v}" for k, v in e["by_source_and_set"].items()] + [""]
    L += ["## 2. Per-model detection (whole documents, default thresholds)", ""]
    L += claim("Detection by generator; same-model training rows by normalised model name")
    L += ["| set | generator | vendor | n | likely | possibly | AUROC vs the set's humans (n) | same-model training rows |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res["per_model"]:
        L.append(f"| {r['set']} | {r['generator']} | {r['vendor']} | {r['n']} | {pc(r['likely'])} | "
                 f"{pc(r['possibly'])} | {f3(r['auroc_vs_humans'])} ({r['n_humans']}) | {r['same_model_train_rows']} |")
    L += ["", "## 3. Generalisation", ""]
    L += claim("AI chunks: 'likely' rate by vendor, out-of-fold vs held-out")
    L += ["| vendor | OOF | held-out |", "|---|---|---|"]
    for v, d in g["likely_by_vendor_oof_vs_held_out"].items():
        L.append(f"| {v} | {pc(d.get('oof'))} | {pc(d.get('held_out'))} |")
    L += [""] + claim("Held-out families: model A (no 2025-26 frontier training rows) vs model B")
    L += ["| held-out family | n | AUROC A / B | 'likely' TPR A / B | FPR A / B |", "|---|---|---|---|---|"]
    for f, d in g["held_out_by_family_A_vs_B"].items():
        a, b = d.get("A", {}), d.get("B", {})
        L.append(f"| {f} | {b.get('n', a.get('n'))} | {f3(a.get('auroc'))} / {f3(b.get('auroc'))} | "
                 f"{pc(a.get('tpr_likely'))} / {pc(b.get('tpr_likely'))} | {pc(a.get('fpr_likely'))} / "
                 f"{pc(b.get('fpr_likely'))} |")
    L += [""] + claim("Repeat runs")
    L += [f"B r1 and B r2 (separate processes) give identical scores on {g['B_r1_vs_B_r2_identical_scores']} of "
          f"{g['B_r1_rows']} rows.", ""]
    L += ["## 4. Test-set reuse", ""]
    L += claim("Per-document caches by bundle fingerprint")
    L += [f"{ru['doc_caches_by_fingerprint']}", ""]
    L += claim("Training runs with held-out views")
    L += [f"- `{k}`: fingerprint {v['fingerprint']}, held-out AUROC {f3(v['held_out_auroc'])}"
          for k, v in ru["training_reports"].items()] + [""]
    L += claim("Order of decisions and results (first commit of each file)")
    L += [f"- `{k}`: {v}" for k, v in ru["first_commits"].items()] + [""]
    L += ["## 5. Models and tools", ""]
    L += claim("Bundle and boosting rounds")
    L += [f"Schema {mt['schema_version']}; meta-model rounds {mt['n_rounds']} (early-stopping rounds per fold "
          f"{mt['fold_rounds']}).", ""]
    L += claim("Model provenance (data/raw/_provenance.tsv)")
    L += [f"- `{k}`: {v['url']} @ {v['revision'][:12]} ({v['licence']})" for k, v in mt["provenance"].items()] + [""]
    L += claim("Baseline caches")
    L += [f"- `{k}`: revision {str(v['revision'])[:12]}, complete {v['complete']}, {v['n']} documents"
          for k, v in mt["baselines"].items()] + [""]
    L += claim("Locked versions")
    L += [f"- {v}" for v in mt["lock"].values()] + [""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join(ROOT, "bundle"))
    ap.add_argument("--audit", default=os.path.join(ROOT, "data", "processed", "audit.json"),
                    help="the data audit the bundle was trained with")
    ap.add_argument("--tag", default="B_r1", help="the training run of the bundle")
    args = ap.parse_args()
    fp = open(os.path.join(args.bundle, "fingerprint.txt")).read().strip()
    rep_b = json.load(open(os.path.join(ROOT, "results", "reports", f"{args.tag}.json")))
    assert rep_b["fingerprint"] == fp, f"bundle {fp} is not run {args.tag}"
    rep_a = json.load(open(os.path.join(ROOT, "results", "reports", "A_r1.json")))
    tb = {float(k): v for k, v in rep_b["thresholds"].items()}
    ta = {float(k): v for k, v in rep_a["thresholds"].items()}
    rows, excl = load_rows(args.audit)
    idx = train_index(rows)
    res = {"fingerprint": fp, "audit": os.path.relpath(args.audit, ROOT), "n_rows": len(rows), "n_excluded": len(excl),
           "contamination": contamination(fp, rows, idx, tb), "eval_copies_in_training": eval_copies(rows),
           "per_model": per_model(fp, rows),
           "generalisation": generalisation(rows, tb, ta), "reuse": reuse(fp),
           "models_tools": models_tools(args.bundle, fp)}
    os.makedirs(os.path.join(ROOT, "results", "audit"), exist_ok=True)
    out = os.path.join(ROOT, "results", "audit", f"m6__{fp}.json")
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    os.replace(out + ".tmp", out)
    res["tag"] = args.tag
    with open(os.path.join(ROOT, "results", "audit", f"claims__{fp}.md"), "w") as fh:
        fh.write(markdown(res))
    c = res["contamination"]
    print(f"wrote {out}")
    print("test rows:", c["test_rows"], "groups straddling:", c["groups_straddling"])
    for s, r in c["sets"].items():
        print(f"  {s}: ge3 {r['docs_ge3']} ge10 {r['docs_ge10']} max share {r['max_share_in_training']}")
    print("per-model rows:", len(res["per_model"]), "reuse:", res["reuse"]["doc_caches_by_fingerprint"])


if __name__ == "__main__":
    main()

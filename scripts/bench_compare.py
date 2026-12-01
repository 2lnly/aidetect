"""Same-item comparison with other detectors -> docs/COMPARISON.md (REBUILD.md §8.6; comparison only).

  .venv/bin/python -I scripts/bench_compare.py [--bundle bundle]

- Ours: the per-document results of scripts/eval_docs.py (results/docs_eval/<set>__<fingerprint>.json), scored
  whole through the production API. A cache made by another bundle is never read. Documents with too little prose
  get no verdict from us and are left out of our rates (counted).
- Locally run detectors: scripts/run_baselines.py caches (results/bench/baseline_<det>__<set>.json), each at its
  default threshold P(AI) > 0.5; a cache without its `complete` flag is labelled partial.
- Published outputs of other detectors come with the evaluation sets (meta["detectors"], attached by the loaders
  from the benchmark repositories; DATA_SOURCES §5), or are the README aggregates of the 2026 benchmark.
- Contamination: our rates are also given without the documents that share >= 3 8-word shingles with a training
  row ("clean").
- Writes results/bench/comparison__<fingerprint>.json and docs/COMPARISON.md.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from corpus.corpora import ROOT
from corpus.evalsets import load_set

LIKELY = {"likely AI-generated", "very likely AI-generated"}
POSSIBLY = LIKELY | {"possibly AI-generated / AI-assisted"}
LOCAL = {"desklib": "Desklib v1.01 (run here)", "openai-roberta": "OpenAI RoBERTa (run here)"}
BIAS_DETECTORS = {"GPTZero": "GPTZero", "OriginalityAI": "Originality.ai", "ZeroGPT": "ZeroGPT", "Sapling": "Sapling",
                  "Crossplag": "Crossplag", "Quil": "Quill.org", "HFOpenAI": "OpenAI/RoBERTa (HF, 2023 run)"}
BIAS_SUBSETS = [  # (subset, description) in the paper's order
    ("TOEFL_real_91", "TOEFL essays by non-native students"),
    ("HewlettStudentEssay_real_88", "US 8th-grade essays (Hewlett/ASAP)"),
    ("CollegeEssay_real_70", "US college admission essays"),
    ("CS224N_real_145", "Stanford CS224N abstracts"),
    ("TOEFL_gpt4polished_91", "TOEFL essays polished by GPT-4"),
    ("HewlettStudentEssay_GPTsimplify_88", "8th-grade essays simplified by GPT-4"),
    ("CollegeEssay_gpt3_31", "ChatGPT college admission essays"),
    ("CollegeEssay_gpt3PromptEng_31", "ChatGPT college essays after a 'use literary language' self-edit"),
    ("CS224N_gpt3_145", "ChatGPT abstracts"),
    ("CS224N_gpt3PromptEng_145", "ChatGPT abstracts after a 'technical language' self-edit"),
]
BIAS_PAIRS = [("TOEFL_real_91", "CollegeEssay_gpt3_31"), ("HewlettStudentEssay_real_88", "CollegeEssay_gpt3_31"),
              ("CollegeEssay_real_70", "CollegeEssay_gpt3_31"), ("CS224N_real_145", "CS224N_gpt3_145"),
              ("CS224N_real_145", "CS224N_gpt3PromptEng_145")]
BENCH2026 = {  # README of mattc95/2026-AI-DETECTOR-BENCHMARK (commit f802ae0): (accuracy, AI detection rate, human FPR, n)
    "all": {"GPTHumanizer": (98.00, 96.00, 0.00, 1000), "GPTZero": (98.70, 99.60, 2.20, 998),
            "ZeroGPT": (88.20, 94.80, 18.40, 1000), "Sapling": (88.60, 96.60, 19.40, 1000)},
    "50-200": {"GPTHumanizer": (95.33, 90.67, 0.00, 300), "GPTZero": (96.67, 99.33, 6.00, 300),
               "ZeroGPT": (85.33, 91.33, 20.67, 300), "Sapling": (85.33, 95.33, 24.67, 300)},
    "200-500": {"GPTHumanizer": (99.00, 98.00, 0.00, 400), "GPTZero": (99.25, 99.50, 1.00, 400),
                "ZeroGPT": (91.00, 99.50, 17.50, 400), "Sapling": (89.25, 97.00, 18.50, 400)},
    "500-1000": {"GPTHumanizer": (99.33, 98.67, 0.00, 300), "GPTZero": (100.00, 100.00, 0.00, 298),
                 "ZeroGPT": (87.33, 92.00, 17.33, 300), "Sapling": (91.00, 97.33, 15.33, 300)},
}
# SlopBench: the supervised classifiers among SlopTotal's engines (their own rule is P(AI) > 0.5); the statistical
# engines have no such rule and appear in the AUROC table only
SLOP_RATE_ENGINES = ["TMR Detector", "Desklib DeBERTa", "Fakespot", "SuperAnnotate", "E5-Small", "BERT-tiny RAID",
                     "ChatGPT Detector", "OpenAI Detector"]
SLOP_CUT = 55  # SlopTotal calls a text AI at a score of 55 or more (0-100 scale)


# ---------------------------------------------------------------------------------------------------- inputs
class Ours:
    """Our cached document results for one set, checked against the bundle being reported."""

    def __init__(self, set_name, fp):
        p = os.path.join(ROOT, "results", "docs_eval", f"{set_name}__{fp}.json")
        s = os.path.join(ROOT, "results", "eval", f"{set_name}__{fp}.json")
        self.ok = os.path.exists(p)
        self.docs, self.complete = {}, False
        if self.ok:
            d = json.load(open(p))
            if d.get("fingerprint") != fp:
                raise SystemExit(f"{p} was made by another bundle")
            self.docs = d["docs"]
            self.complete = os.path.exists(s) and json.load(open(s)).get("complete", False)

    def get(self, i):
        r = self.docs.get(i)
        return None if r is None or r.get("logit") is None else r

    def logit(self, i):
        r = self.get(i)
        return np.nan if r is None else r["logit"]

    def clean(self, i):
        r = self.docs.get(i)
        return r is not None and r["contamination"]["rows_ge3"] == 0

    def status(self, ids):
        miss = sum(1 for i in ids if i not in self.docs)
        uns = sum(1 for i in ids if i in self.docs and self.docs[i].get("logit") is None)
        return {"n": len(ids), "scored_by_us": len(ids) - miss - uns, "not_yet_scored": miss, "too_little_prose": uns,
                "contaminated_ge3": sum(1 for i in ids if i in self.docs and not self.clean(i))}


PARTIAL = set()


def local(set_name):
    """{det: {id: p_ai}} of the detectors run here on this set."""
    out = {}
    for det in LOCAL:
        p = os.path.join(ROOT, "results", "bench", f"baseline_{det}__{set_name}.json")
        if os.path.exists(p):
            d = json.load(open(p))
            out[det] = {k: v["p_ai"] for k, v in d["docs"].items()}
            if not d.get("complete"):
                PARTIAL.add((set_name, det))
    return out


def name(det, set_name=None):
    n = LOCAL.get(det, det)
    return n + (" (partial)" if (set_name, det) in PARTIAL else "")


# ---------------------------------------------------------------------------------------------------- metrics
def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    m = ~np.isnan(s)
    if len(set(y[m])) < 2:
        return None
    return float(roc_auc_score(y[m], s[m]))


def rate(flags):
    """[share, n] over the decided items (None share when there are none)."""
    f = [x for x in flags if x is not None]
    return [float(np.mean(f)) if f else None, len(f)]


def ours_rates(o, ids):
    out = {}
    for col, field, tiers in (("ours_likely", "verdict_default", LIKELY), ("ours_possibly", "verdict_default", POSSIBLY),
                              ("essay_likely", "verdict_school_essay", LIKELY),
                              ("essay_possibly", "verdict_school_essay", POSSIBLY)):
        out[col] = rate([None if o.get(i) is None else o.get(i)[field] in tiers for i in ids])
    out["ours_likely_clean"] = rate([None if o.get(i) is None or not o.clean(i) else
                                     o.get(i)["verdict_default"] in LIKELY for i in ids])
    return out


def det_rates(dets, ids):
    """dets: {name: {id: bool flag or None}}"""
    return {d: rate([f.get(i) for i in ids]) for d, f in dets.items()}


def det_aurocs(o, scores, ids, y):
    out = {"ours": auroc(y, [o.logit(i) for i in ids])}
    for d, s in scores.items():
        out[d] = auroc(y, [s.get(i, np.nan) for i in ids])
    return out


# ---------------------------------------------------------------------------------------------------- sections
def compare_groups(o, set_name, groups, scores, flags, pairs=()):
    """Generic section: rates per group, AUROC per (human group, AI group) pair."""
    res = {"status": o.status(list(dict.fromkeys(i for ids in groups.values() for i in ids))), "complete": o.complete,
           "groups": {},
           "auroc": {}}
    for g, ids in groups.items():
        res["groups"][g] = {"n": len(ids), **ours_rates(o, ids), **det_rates(flags, ids)}
    for hk, ak in pairs:
        ids = groups[hk] + groups[ak]
        y = [0] * len(groups[hk]) + [1] * len(groups[ak])
        res["auroc"][f"{hk} vs {ak}"] = det_aurocs(o, scores, ids, y)
    return res


def _binary(v):
    return None if v is None else bool(v)


def compare_bias(o):
    items = list(load_set("bias"))
    loc = local("bias")
    groups = defaultdict(list)
    for i, _, m in items:
        groups[m["subset"]].append(i)
    scores = {BIAS_DETECTORS[k]: {i: float(m["detectors"][k]) for i, _, m in items if k in m["detectors"]}
              for k in BIAS_DETECTORS}
    flags = {d: {i: v > 0.5 for i, v in s.items()} for d, s in scores.items()}
    for det, s in loc.items():
        scores[name(det, "bias")] = s
        flags[name(det, "bias")] = {i: v > 0.5 for i, v in s.items()}
    groups = {k: groups[k] for k, _ in BIAS_SUBSETS}
    return compare_groups(o, "bias", groups, scores, flags, BIAS_PAIRS)


def compare_humdet(o):
    items = list(load_set("humdet"))
    loc = local("humdet")
    groups = defaultdict(list)
    for i, _, m in items:
        groups["human" if m["label"] == 0 else f"AI ({m['subset']})"].append(i)
        if m["label"] == 1:
            groups["AI, all"].append(i)
    meta = {i: m for i, _, m in items}
    dd = {i: m["detectors"] for i, m in meta.items()}
    scores = {"Pangram": {i: d["pangram"] for i, d in dd.items()},
              "GPTZero": {i: d["gptzero"] for i, d in dd.items()}}
    flags = {"Pangram ('Highly Likely AI')": {i: d["pangram_prediction"] == "Highly Likely AI" for i, d in dd.items()},
             "Pangram (also 'Possibly AI')": {i: d["pangram_prediction"] != "Unlikely AI" for i, d in dd.items()},
             "GPTZero": {i: d["gptzero_predicted_class"] == "ai" for i, d in dd.items()},
             "Binoculars (low-FPR setting)": {i: d["binoculars_lowfpr"] == "Most likely AI-generated"
                                              for i, d in dd.items()},
             "expert majority (5 people)": {i: m["expert_majority_vote"] == "Machine-Generated"
                                            for i, m in meta.items()}}
    for det, s in loc.items():
        scores[name(det, "humdet")] = s
        flags[name(det, "humdet")] = {i: v > 0.5 for i, v in s.items()}
    order = ["human", "AI, all"] + sorted(k for k in groups if k.startswith("AI ("))
    groups = {k: groups[k] for k in order}
    pairs = [("human", k) for k in order[1:]]
    return compare_groups(o, "humdet", groups, scores, flags, pairs)


def compare_bench2026(o):
    items = list(load_set("bench2026"))
    loc = local("bench2026")
    groups = defaultdict(list)
    for i, _, m in items:
        lab = "human" if m["label"] == 0 else "AI"
        groups[f"{lab}, all"].append(i)
        groups[f"{lab}, {m['word_bucket']} words"].append(i)
    scores = {name(d, "bench2026"): s for d, s in loc.items()}
    flags = {name(d, "bench2026"): {i: v > 0.5 for i, v in s.items()} for d, s in loc.items()}
    buckets = sorted({k.split(", ")[1] for k in groups if not k.endswith("all")}, key=lambda b: int(b.split("-")[0]))
    order = ["human, all", "AI, all"] + [f"{lab}, {b}" for b in buckets for lab in ("human", "AI")]
    groups = {k: groups[k] for k in order if k in groups}
    pairs = [("human, all", "AI, all")] + [(f"human, {b}", f"AI, {b}") for b in buckets]
    res = compare_groups(o, "bench2026", groups, scores, flags, pairs)
    res["published"] = BENCH2026
    return res


def compare_slop(o):
    items = list(load_set("slop"))
    loc = local("slop")
    meta = {i: m for i, _, m in items}
    groups = defaultdict(list)
    for i, _, m in items:
        sub = m["subset"]
        if sub.startswith("human-essay-"):
            groups["human essays"].append(i)
        elif sub.startswith("ai-essay-"):
            groups["AI essays (paired)"].append(i)
        else:
            groups[f"{sub} ({'human' if m['label'] == 0 else 'AI' if m['label'] == 1 else 'mixed'})"].append(i)
    det = {i: m["detectors"] for i, m in meta.items()}
    scores = {"SlopTotal, calibrated (held-out)": {i: d["sloptotal_calibrated"] for i, d in det.items()
                                                   if d.get("sloptotal_calibrated") is not None},
              "SlopTotal, pre-calibration": {i: d["sloptotal_precal"] for i, d in det.items()}}
    flags = {k: {i: v >= SLOP_CUT for i, v in s.items()} for k, s in scores.items()}
    engines = sorted({e for d in det.values() for e in d.get("sloptotal_engines", {})})
    for e in engines:
        scores[e] = {i: d["sloptotal_engines"][e] for i, d in det.items() if e in d.get("sloptotal_engines", {})}
    for e in SLOP_RATE_ENGINES:
        flags[e] = {i: v > 0.5 for i, v in scores[e].items()}
    for d, s in loc.items():
        scores[name(d, "slop")] = s
        flags[name(d, "slop")] = {i: v > 0.5 for i, v in s.items()}
    order = ["human essays", "AI essays (paired)"] + sorted(k for k in groups if k not in ("human essays",
                                                                                          "AI essays (paired)"))
    groups = {k: groups[k] for k in order}
    res = compare_groups(o, "slop", groups, scores, flags, [("human essays", "AI essays (paired)")])
    res["engines"] = engines
    return res


def compare_essays(o_by_set, set_names, title_sets):
    """asap (asap_human + asap_claude), persuade, ellipse, kaggle: ours and the local detectors on the same essays."""
    items, o_of = [], {}
    for s in set_names:
        for i, _, m in load_set(s):
            items.append((i, m))
            o_of[i] = o_by_set[s]
    loc = {}
    for s in set_names:
        for d, sc in local(s).items():
            loc.setdefault(name(d, s), {}).update(sc)
    groups = defaultdict(list)
    for i, m in items:
        if m["label"] == 0:
            groups["human"].append(i)
        else:
            groups["AI, all"].append(i)
            groups[f"AI ({m.get('generator')})"].append(i)
    order = ["human", "AI, all"] + sorted(k for k in groups if k.startswith("AI ("))
    groups = {k: groups[k] for k in order if k in groups}

    class Joined:
        def __init__(self):
            self.complete = all(o_by_set[s].complete for s in set_names)

        def get(self, i):
            return o_of[i].get(i)

        def logit(self, i):
            return o_of[i].logit(i)

        def clean(self, i):
            return o_of[i].clean(i)

        def status(self, ids):
            out = defaultdict(int)
            for s in set_names:
                for k, v in o_by_set[s].status([i for i in ids if o_of[i] is o_by_set[s]]).items():
                    out[k] += v
            return dict(out)

    o = Joined()
    flags = {d: {i: v > 0.5 for i, v in s.items()} for d, s in loc.items()}
    pairs = [("human", k) for k in order[1:] if k in groups and "human" in groups]
    res = compare_groups(o, title_sets, groups, loc, flags, pairs)
    if title_sets == "kaggle":
        meta = dict(items)
        res["auroc_within_prompt"] = {k: within_prompt(o, loc, groups[k], groups["human"], meta)
                                      for k in groups if k.startswith("AI")}
    return res


def within_prompt(o, loc, ai, hum, meta):
    """Each prompt's AI essays against that prompt's human essays, averaged with the AI essays' weights; prompts with
    fewer than 10 human essays are left out."""
    res = {}
    for det in ("ours", *loc):
        def sc(i):
            return o.logit(i) if det == "ours" else loc[det].get(i, np.nan)
        num = den = 0.0
        for p in sorted({meta[i]["prompt_name"] for i in ai}):
            a = [i for i in ai if meta[i]["prompt_name"] == p]
            h = [i for i in hum if meta[i]["prompt_name"] == p]
            v = auroc([0] * len(h) + [1] * len(a), [sc(i) for i in h + a]) if len(h) >= 10 else None
            if v is not None:
                num, den = num + len(a) * v, den + len(a)
        res[det] = num / den if den else None
    return res


def compare_fewshot(o, oh):
    """Few-shot imitations against the PERSUADE human essays of the persuade set."""
    ai = [(i, m) for i, _, m in load_set("fewshot")]
    hum = [i for i, _, _ in load_set("persuade")]
    la, lh = local("fewshot"), local("persuade")
    scores = {name(d, "fewshot"): {**lh[d], **la[d]} for d in la if d in lh}
    flags = {d: {i: v > 0.5 for i, v in s.items()} for d, s in scores.items()}
    src = {i: o for i, _ in ai}
    src.update({i: oh for i in hum})

    class Joined:
        complete = o.complete and oh.complete

        def get(self, i):
            return src[i].get(i)

        def logit(self, i):
            return src[i].logit(i)

        def clean(self, i):
            return src[i].clean(i)

        def status(self, ids):
            a = o.status([i for i in ids if src[i] is o])
            return a

    groups = defaultdict(list)
    for i, m in ai:
        groups["AI, all"].append(i)
        groups[f"AI ({m['generator']})"].append(i)
    order = ["human (PERSUADE)", "AI, all"] + sorted(k for k in groups if k.startswith("AI ("))
    groups["human (PERSUADE)"] = hum
    groups = {k: groups[k] for k in order}
    res = compare_groups(Joined(), "fewshot", groups, scores, flags, [("human (PERSUADE)", k) for k in order[1:]])
    res["status"] = o.status([i for i, _ in ai])
    res["status_humans"] = oh.status(hum)
    return res


# ---------------------------------------------------------------------------------------------------- markdown
def pct(r):
    if r is None or r[0] is None:
        return "–"
    return f"{100 * r[0]:.1f}%"


def table(sec, set_name, label_fn=lambda k: k, ess=True):
    g0 = next(iter(sec["groups"].values()))
    dets = [k for k in g0 if k not in ("n", "ours_likely", "ours_possibly", "essay_likely", "essay_possibly",
                                       "ours_likely_clean")]
    hdr = ["texts", "n", "ours (likely)", "ours (possibly)"] + (["ours, essay profile (likely)",
                                                                  "ours, essay profile (possibly)"] if ess else []) + \
        ["ours (likely), clean only"] + dets
    L = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for k, g in sec["groups"].items():
        cells = [label_fn(k), str(g["n"]), pct(g["ours_likely"]), pct(g["ours_possibly"])]
        if ess:
            cells += [pct(g["essay_likely"]), pct(g["essay_possibly"])]
        cells += [f"{pct(g['ours_likely_clean'])} (n {g['ours_likely_clean'][1]})"] + [pct(g[d]) for d in dets]
        L.append("| " + " | ".join(cells) + " |")
    return L


def auroc_table(sec):
    if not sec["auroc"]:
        return []
    cols = list(next(iter(sec["auroc"].values())))
    L = ["", "AUROC (threshold-free; higher = better separation):", "",
         "| pair | " + " | ".join(cols) + " |", "|" + "---|" * (1 + len(cols))]
    for k, a in sec["auroc"].items():
        L.append(f"| {k} | " + " | ".join("–" if a[c] is None else f"{a[c]:.3f}" for c in cols) + " |")
    return L


def status_line(sec):
    s = sec["status"]
    out = (f"Scored by us: {s['scored_by_us']} of {s['n']} ({s['too_little_prose']} with too little prose, "
           f"{s['not_yet_scored']} not yet scored); {s['contaminated_ge3']} share >= 3 8-word shingles with a "
           "training row (left out of the 'clean only' column).")
    return out + ("" if sec["complete"] else " **INCOMPLETE: scoring still running; numbers are partial.**")


INTRO = """# Same-item comparison with other detectors

Generated by `scripts/bench_compare.py` for bundle `{fp}` (model B, run r1). Every comparison uses the **same
documents** the other detectors were run on, scored whole through our production API. Published detector outputs are
as old as the runs that made them; Desklib v1.01 (`desklib/ai-text-detector-v1.01`, revision {dk}) and OpenAI's
RoBERTa detector (`openai-community/roberta-base-openai-detector`, revision {rb}) were run here on the same text, each
at its default threshold of 0.5.

- **ours (likely)** = flagged "likely" or "very likely AI-generated" (the 1%-false-positive tier); **ours (possibly)**
  also counts "possibly AI-generated / AI-assisted" (the 5% tier).
- **essay profile**: the same scores with the opt-in school-essay thresholds (`--profile school_essay`).
- **clean only**: our 'likely' rate without the documents that share at least 3 8-word shingles with a training row.
- Human rows: share wrongly flagged (lower is better). AI rows: share detected (higher is better).
- No detector is proof of AI use; see `docs/RESULTS.md` for Wilson intervals and the parity verdict.
"""


def markdown(res, fp):
    def rev(det):
        p = os.path.join(ROOT, "results", "bench", f"baseline_{det}__bias.json")
        return f"`{json.load(open(p))['revision'][:12]}`" if os.path.exists(p) else "(not run)"
    L = [INTRO.format(fp=fp, dk=rev("desklib"), rb=rev("openai-roberta"))]
    if "bias" in res:
        b = res["bias"]
        desc = dict(BIAS_SUBSETS)
        L += ["## Student essays: Liang et al. 2023 (ChatGPT-Detector-Bias)", "",
              "Seven detectors' outputs from early 2023, published with the paper (AI if score > 0.5, which reproduces "
              "the paper's 61.2% mean false-positive rate on the TOEFL essays), and the two detectors run here. "
              "GPT-edited human rows are shown as measured; whether flagging them is right depends on policy.", "",
              status_line(b), ""]
        L += table(b, "bias", lambda k: desc.get(k, k)) + auroc_table(b) + [""]
    if "humdet" in res:
        h = res["humdet"]
        L += ["## Magazine and news articles: Russell et al. 2025 (human_detectors)", "",
              "150 human articles and 150 AI articles written from their titles (GPT-4o, GPT-4o paraphrased, Claude, "
              "o1-pro, o1-pro with an evasion prompt). Pangram, GPTZero and Binoculars outputs (January 2025) and the "
              "majority of five expert annotators are as published. Pangram is shown at its top label ('Highly Likely "
              "AI', like our 'likely') and also counting 'Possibly AI' (like our 'possibly'); GPTZero counts as AI when "
              "its predicted class is 'ai'.", "", status_line(h), ""]
        L += table(h, "humdet", ess=False) + auroc_table(h) + [""]
    if "bench2026" in res:
        b = res["bench2026"]
        L += ["## Web texts: 2026 AI Detector Benchmark", "",
              "500 human web texts (The Pile) and 500 texts of ten 2023-2025 models, in three length buckets. The "
              "other detectors' numbers are only published as aggregates (README at commit f802ae0); they cover the "
              "same items.", "", status_line(b), ""]
        L += table(b, "bench2026", ess=False) + auroc_table(b)
        L += ["", "Published aggregates (accuracy / AI detected / human flagged, %):", "",
              "| bucket | " + " | ".join(b["published"]["all"]) + " |", "|" + "---|" * (1 + len(b["published"]["all"]))]
        for bk, row in b["published"].items():
            L.append(f"| {bk} | " + " | ".join(f"{a:.1f} / {t:.1f} / {f:.1f} (n {n})" for a, t, f, n in row.values())
                     + " |")
        L.append("")
    if "slop" in res:
        s = res["slop"]
        L += ["## Student essays vs 2026 models: SlopBench (SlopTotal)", "",
              "SlopBench's copies of Liang et al.'s TOEFL, US 8th-grade and college essays, each paired with an essay "
              "a 2026 model wrote for the same question, plus SlopBench's essay hard cases. SlopTotal's ensemble "
              f"(AI at a score of {SLOP_CUT} or more; calibrated = its leave-one-source-out held-out score) and its "
              "supervised engines (P(AI) > 0.5) are as published with the benchmark; its statistical engines appear "
              "in the AUROC table only.", "", status_line(s), ""]
        L += table(s, "slop") + auroc_table(s) + [""]
    for key, title, note in (
            ("asap", "US grades 7-10: ASAP essays and Claude essays on the same prompts",
             "1,000 ASAP essays from prompt sets 1, 2, 7 and 8 (entity tags filled) and 48 essays written here by four "
             "Claude models for the same prompts; none used for training."),
            ("persuade", "US grades 6-12: PERSUADE 2.0 essays never trained on", "1,000 PERSUADE 2.0 essays."),
            ("ellipse", "English learners, grades 8-12: ELLIPSE essays never trained on", "600 ELLIPSE essays."),
            ("kaggle", "US grades 6-12: the Kaggle 'LLM - Detect AI Generated Text' test essays",
             "All 2,209 released AI test essays (PaLM 2 / Gemini 1.0 / GPT-4 family, written few-shot from real "
             "student essays) and 1,500 of the human ones. The competition leaderboard used a hidden test set, so its "
             "scores are not comparable."),
            ("fewshot", "US grades 6-12: small local models imitating student essays (few-shot)",
             "Essays written here by Llama 3.2 3B Instruct, Granite 4.1 3B, SmolLM3 3B and Qwen3.5 4B as raw text "
             "completers after three PERSUADE essays (`scripts/gen_fewshot.py`), against the human essays of the "
             "PERSUADE section; never trained on.")):
        e = res.get(key)
        if not e:
            continue
        L += [f"## {title}", "", note, "", status_line(e), ""] + table(e, key) + auroc_table(e)
        wp = e.get("auroc_within_prompt")
        if wp:
            cols = list(next(iter(wp.values())))
            L += ["", "AUROC within prompt (each prompt's AI essays against that prompt's human essays, weighted by the "
                      "AI essays; prompts with fewer than 10 human essays left out):", "",
                  "| AI texts | " + " | ".join(cols) + " |", "|" + "---|" * (1 + len(cols))]
            L += [f"| {k} | " + " | ".join("–" if a[c] is None else f"{a[c]:.3f}" for c in cols) + " |"
                  for k, a in wp.items()]
        L.append("")
    missing = [s for s in ("gedecmp", "flagged ELLIPSE") if s not in res]
    if missing:
        L += ["## Not rebuilt yet", "", "The first build also compared on the GEDE database's detector outputs and on "
              "Sukhanov 2026's nine open detectors on ELLIPSE; those two sections are not part of this report yet.", ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join(ROOT, "bundle"))
    ap.add_argument("--md", default=os.path.join(ROOT, "docs", "COMPARISON.md"))
    args = ap.parse_args()
    fp = open(os.path.join(args.bundle, "fingerprint.txt")).read().strip()
    res = {"fingerprint": fp}
    for s, fn in (("bias", compare_bias), ("humdet", compare_humdet), ("bench2026", compare_bench2026),
                  ("slop", compare_slop)):
        o = Ours(s, fp)
        if o.ok:
            res[s] = fn(o)
    o_by = {s: Ours(s, fp) for s in ("asap_human", "asap_claude", "persuade", "ellipse", "kaggle", "fewshot")}
    if o_by["asap_human"].ok and o_by["asap_claude"].ok:
        res["asap"] = compare_essays(o_by, ["asap_human", "asap_claude"], "asap")
    for s in ("persuade", "ellipse", "kaggle"):
        if o_by[s].ok:
            res[s] = compare_essays(o_by, [s], s)
    if o_by["fewshot"].ok and o_by["persuade"].ok:
        res["fewshot"] = compare_fewshot(o_by["fewshot"], o_by["persuade"])
    os.makedirs(os.path.join(ROOT, "results", "bench"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "bench", f"comparison__{fp}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    with open(args.md, "w") as fh:
        fh.write(markdown(res, fp))
    print(f"wrote {args.md}: sections {[k for k in res if k != 'fingerprint']}")


if __name__ == "__main__":
    main()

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


def compare_essays(o_by_set, set_names, title_sets, human_key=None):
    """asap (asap_human + asap_claude), persuade, ellipse, kaggle, wi, fce: ours and the local detectors on the same
    essays; human_key splits the human texts into groups by that meta field as well."""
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
            if human_key:
                groups[f"human ({m.get(human_key)})"].append(i)
        else:
            groups["AI, all"].append(i)
            groups[f"AI ({m.get('generator')})"].append(i)
    order = ["human"] + sorted(k for k in groups if k.startswith("human (")) + ["AI, all"] + \
        sorted(k for k in groups if k.startswith("AI ("))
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
    pairs = [("human", k) for k in order if k.startswith("AI") and k in groups and "human" in groups]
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


GEDE_DETECTORS = {"gpt-zero": "GPTZero", "ghostbuster": "Ghostbuster", "fast-detect-gpt": "Fast-DetectGPT",
                  "detect-gpt": "DetectGPT", "roberta": "RoBERTa (paper's, other-dataset checkpoint)",
                  "intrinsic-dim": "Intrinsic-Dim (negated)"}


def gede_predictions(ids):
    """The paper's full-text predictions (experiments with max_words = -1) for these answer ids, as its
    evaluation/mixed_dataset.py reads them: RoBERTa is the checkpoint trained on another dataset (PERSUADE's for
    argument-annotated essays, the argument-annotated one otherwise). An answer scored by several experiments of one
    detector keeps its first prediction; differing repeats are counted. Intrinsic dimension is higher for human text,
    so it is negated to read as an AI score."""
    import glob
    from corpus.loaders.gede import _open_db
    z = glob.glob(os.path.join(ROOT, "data", "raw", "Assessing-LLM-Text-Detection-in-Educational-Contexts", "**",
                               "database.db.zip"), recursive=True)[0]
    con = _open_db(z)
    q = """SELECT p.answer_id, p.prediction, e.model AS detector, ds.name AS ds, e.model_checkpoint AS ckpt
           FROM predictions p JOIN experiments e ON p.experiment_id = e.id JOIN answers a ON p.answer_id = a.id
           JOIN questions q ON q.id = a.question_id JOIN datasets ds ON ds.id = q.dataset_id
           WHERE e.max_words = -1 ORDER BY p.id"""
    want = {int(i.split(":")[1]): i for i in ids}
    out, differ = defaultdict(dict), defaultdict(int)
    for r in con.execute(q):
        i = want.get(r["answer_id"])
        if i is None or r["detector"] not in GEDE_DETECTORS:
            continue
        if r["detector"] == "roberta":
            ck = ("persuade/binary/checkpoint-24" if r["ds"] == "argument-annotated-essays"
                  else "argument-annotated-essays/binary/checkpoint-62")
            if not (r["ckpt"] or "").endswith(ck):
                continue
        v = float(r["prediction"]) * (-1 if r["detector"] == "intrinsic-dim" else 1)
        name_ = GEDE_DETECTORS[r["detector"]]
        if i in out[name_]:
            differ[name_] += abs(out[name_][i] - v) > 1e-9
            continue
        out[name_][i] = v
    return dict(out), dict(differ)


def compare_gede(o):
    """GEDE comparison set, without the answers to questions any training row comes from (all of a question's
    answers share the group; the group is in training if a train-split row of our corpora has it)."""
    from corpus.build import read_jsonl
    from corpus.corpora import CORPORA, path
    train_groups = set()
    for c in CORPORA:
        for r in read_jsonl(path(c)):
            g = r["meta"].get("essay_group") or ""
            if r["split"] == "train" and g.startswith("gede:"):
                train_groups.add(g[len("gede:"):])
    items = list(load_set("gedecmp"))
    kept = [(i, m) for i, _, m in items if m["group"] not in train_groups]
    ids = [i for i, _ in kept]
    pub, differ = gede_predictions(ids)
    loc = local("gedecmp")
    scores = {**pub, **{name(d, "gedecmp"): s for d, s in loc.items()}}
    flags = {"GPTZero": {i: v > 0.5 for i, v in pub.get("GPTZero", {}).items()},
             **{name(d, "gedecmp"): {i: v > 0.5 for i, v in s.items()} for d, s in loc.items()}}
    groups = defaultdict(list)
    for i, m in kept:
        pm = m["prompt_mode"]
        mode = "dipper" if pm.startswith("dipper") else pm
        kind = {0: "human", 1: "AI", -1: "LLM-improved human"}[m["label"]]
        groups[f"{kind}, all"].append(i)
        groups[f"{kind} ({mode}, {m['dataset']})" if m["label"] != 0 else f"human ({m['dataset']})"].append(i)
    order = ["human, all"] + sorted(k for k in groups if k.startswith("human (")) + ["AI, all"] + \
        sorted(k for k in groups if k.startswith("AI (")) + ["LLM-improved human, all"] + \
        sorted(k for k in groups if k.startswith("LLM-improved human ("))
    groups = {k: groups[k] for k in order if k in groups}
    pairs = [("human, all", k) for k in groups if k.startswith("AI")]
    res = compare_groups(o, "gedecmp", groups, scores, flags, pairs)
    res.update(n_set=len(items), n_dropped_training_questions=len(items) - len(kept), repeats_differ=differ)
    return res


FLAGGED = os.path.join(ROOT, "data", "raw", "flagged", "results")
FLAGGED_POLICIES = {"default": "default 0.5", "fpr1": "1% native cut", "fpr5": "5% native cut"}


def compare_flagged_ellipse(o):
    """Sukhanov 2026 ("Fixed by AI, Flagged as AI", Dek0rta/flagged): per-essay scores of nine open detectors on
    ELLIPSE's train file (results/scores/<detector>.parquet, ids "ellipse_<text_id>") and each detector's cuts
    (results/main.csv: the classifier default 0.5 where it has one, and the cuts that flag 1% / 5% of 3,000 native
    PERSUADE essays; higher score = AI). On the essays of our ELLIPSE set that come from that file (joined by
    text_id_kaggle): the share each detector flags (score > cut) next to ours."""
    import pandas as pd
    main_ = pd.read_csv(os.path.join(FLAGGED, "main.csv"))
    items = [(i, m) for i, _, m in load_set("ellipse")]
    res = {"rows": []}
    joined = None
    for det in main_["detector"].unique():
        sc = pd.read_parquet(os.path.join(FLAGGED, "scores", f"{det}.parquet"))
        s = dict(zip(sc["id"], sc["score"]))
        ids = [(i, s[f"ellipse_{m['text_id_kaggle']}"]) for i, m in items if f"ellipse_{m['text_id_kaggle']}" in s]
        joined = joined or [i for i, _ in ids]
        for _, r in main_[main_["detector"] == det].iterrows():
            res["rows"].append({"detector": det, "policy": FLAGGED_POLICIES.get(r["policy"], r["policy"]),
                                "cut": float(r["cut"]), "flagged": rate([v > r["cut"] for _, v in ids])})
    res["n"] = len(joined or [])
    res["ours"] = ours_rates(o, joined or [])
    res["status"] = o.status(joined or [])
    res["complete"] = o.complete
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

Generated by `scripts/bench_compare.py` for bundle `{fp}` (run {run}). Every comparison uses the **same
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
    import glob
    run = next((os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(ROOT, "results", "reports", "*.json")))
                if json.load(open(p)).get("fingerprint") == fp), "unknown")
    L = [INTRO.format(fp=fp, run=run, dk=rev("desklib"), rb=rev("openai-roberta"))]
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
            ("wi", "Learners of English: Write & Improve (CEFR A, B, C) and LOCNESS native essays",
             "Decision 008: 300 Write & Improve texts per CEFR level (A beginner, B intermediate, C advanced; "
             "2014-2019) and 50 LOCNESS essays by native English students, at least 150 words, one per writer; "
             "never trained on."),
            ("fce", "Learners of English: Cambridge FCE exam answers (2000-2001)",
             "Decision 008: 500 First Certificate in English exam answers, at least 150 words, one per candidate; "
             "never trained on."),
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
    g = res.get("gedecmp")
    if g:
        L += ["## University and school essays: GEDE (Gehring & Paassen 2025)", "",
              f"The paper's comparison file ({g['n_set']} answers: BAWE university essays, PERSUADE essays and "
              "argument-annotated essays, whose human texts are not redistributed). " +
              (f"The {g['n_dropped_training_questions']} answers to questions that our training rows come from are "
               "left out. " if g["n_dropped_training_questions"] else
               "None of its answers is to a question a training row comes from: the corpus build puts every row of "
               "these questions outside the training split (`scripts/build_essays.py`). ") +
              "Other GEDE questions are training rows, so this set is close to in-distribution for us (it is for "
              "the paper's RoBERTa too). AI texts: GPT-4o-mini and Llama-3.3-70B essays written for the task ('task') and their "
              "DIPPER paraphrases; 'LLM-improved human' = a student essay whose language an LLM improved. The "
              "paper's detectors are as published in its database (full texts); only GPTZero has a threshold "
              "(P(AI) > 0.5), the others appear in the AUROC table only. Samples are small.", "", status_line(g), ""]
        L += table(g, "gedecmp") + auroc_table(g) + [""]
    fe = res.get("flagged_ellipse")
    if fe and fe["n"]:
        ou = fe["ours"]
        L += ["## English learners: nine open detectors on the same ELLIPSE essays (Sukhanov 2026)", "",
              "\"Fixed by AI, Flagged as AI\" (Dek0rta/flagged, 2026) released per-essay scores of nine open detectors "
              f"on ELLIPSE's train file (essays by English learners, grades 8-12). On the {fe['n']} essays of our "
              "ELLIPSE set (never trained on) that come from that file, the share each flags at the paper's cuts: the "
              "classifier default (0.5) and the cuts that flag 1% / 5% of native PERSUADE essays. The paper's "
              "detectors read the first 512 tokens of the raw text; we score the whole essay with Generic_* "
              "placeholders filled. All of these essays are human-written: lower is better.", "", status_line(fe), "",
              "| detector | rule | flagged |", "|---|---|---|",
              f"| ours | likely (1% tier) | {pct(ou['ours_likely'])} |",
              f"| ours | possibly (5% tier) | {pct(ou['ours_possibly'])} |",
              f"| ours | essay profile, likely | {pct(ou['essay_likely'])} |",
              f"| ours | essay profile, possibly | {pct(ou['essay_possibly'])} |"]
        L += [f"| {r['detector']} | {r['policy']} (> {r['cut']:.4g}) | {pct(r['flagged'])} |" for r in fe["rows"]]
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join(ROOT, "bundle"))
    ap.add_argument("--md", default=os.path.join(ROOT, "docs", "COMPARISON.md"))
    args = ap.parse_args()
    fp = open(os.path.join(args.bundle, "fingerprint.txt")).read().strip()
    res = {"fingerprint": fp}
    for s, fn in (("bias", compare_bias), ("humdet", compare_humdet), ("bench2026", compare_bench2026),
                  ("slop", compare_slop), ("gedecmp", compare_gede)):
        o = Ours(s, fp)
        if o.ok:
            res[s] = fn(o)
    o_by = {s: Ours(s, fp) for s in ("asap_human", "asap_claude", "persuade", "ellipse", "kaggle", "fewshot", "wi",
                                     "fce")}
    if o_by["asap_human"].ok and o_by["asap_claude"].ok:
        res["asap"] = compare_essays(o_by, ["asap_human", "asap_claude"], "asap")
    for s in ("persuade", "ellipse", "kaggle", "wi", "fce"):
        if o_by[s].ok:
            res[s] = compare_essays(o_by, [s], s, human_key="level" if s == "wi" else None)
    if o_by["ellipse"].ok and os.path.isdir(FLAGGED):
        res["flagged_ellipse"] = compare_flagged_ellipse(o_by["ellipse"])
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

# `scripts/bench_compare.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Same-item comparison with other detectors -> docs/COMPARISON.md.
* Known: 444 of 909 lines (the file ends at line 909 in its latest known state).
* Line numbers are those of the latest state the transcript shows (after every edit listed below). A fragment printed before an edit has been renumbered and has that edit applied.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Edits applied, in order

* [139] Python replace script: ASAP note gains the 'no training row shares more than three 8-word sequences' clause (4 lines -> 5); the PERSUADE and ELLIPSE titles and notes rewritten ('never trained on', overlap described; 6 lines -> 13); 'never-seen ELLIPSE set' replaced in compare_flagged_ellipse's docstring and in the flagged-ELLIPSE Markdown note.
* [144] Python replace script: ELLIPSE note's overlap sentence tightened (2 lines -> 2).
* [833] Python replace script: `compare_fewshot(o, oh)` added after within_prompt(), the few-shot Markdown section added before the SlopBench section, and main() scores it.
* [846] Python replace script: wording of the few-shot note ('..., on the ten PERSUADE prompts the Kaggle test does not use. Generations that ...'), same line count.

## Notes

* The tool output trims leading and trailing blank lines: `sed -n 540,548p` at [129] began with `def compare_flagged_ellipse` (line 542 then, 574 now, as `grep -n "^def "` at [801] confirms), so the two lines before it (572-573 now) are blank but are not listed as known.
* Lines 776-784 were printed at [129] as lines 708-716, before the edits of [139] (+8 lines above them) and [833] (+60 above them: the 32-line compare_fewshot and the 28-line few-shot Markdown section).
* End of file: `sed -n 811,850p` at [805] stopped at `main()` (line 846 then).

## Records used

* [40] `grep -n "share no text\|never used\|never seen\|never trained" scripts/bench_compare.py ... | cut -c1-400` (lines 628, 630, 631, 633, 634 before [139]; also in [119])
* [119] `sed -n 618,640p scripts/bench_compare.py`
* [124] `grep -n "never-seen\|never seen\|never used\|share no text\|no text with" scripts/*.py ... | cut -c1-250` (lines 544, 630, 631, 633, 634, 713 before [139]; also in [119] and [129])
* [129] `sed -n 540,548p scripts/bench_compare.py; sed -n 708,716p scripts/bench_compare.py`
* [139] Python replace script on scripts/bench_compare.py, then `sed -n 143,146p scripts/eval_docs.py`
* [144] Python replace script on scripts/bench_compare.py and scripts/eval_docs.py, then `sed -n 143,150p scripts/eval_docs.py`
* [151] `grep -n "add_argument" scripts/bench_compare.py`
* [197] `grep -n "def load_scores\|docs_eval" scripts/bench_compare.py`
* [801] `grep -n "^def \|..." scripts/bench_compare.py`
* [805] `sed -n 60,175p; sed -n 386,452p; sed -n 640,700p; sed -n 811,850p scripts/bench_compare.py`
* [824] `grep -n "^LOCAL\|^NAMES\|^LIKELY\|^POSSIBLY" scripts/bench_compare.py; sed -n 575,622p scripts/bench_compare.py`
* [833] Python replace script on scripts/bench_compare.py, then `grep -n "^import\|^from collections" scripts/bench_compare.py`
* [846] Python replace script on scripts/bench_compare.py, then `grep -n "def export_comparison" -A40 scripts/export_dashboard.py | grep -n ...`

## Fragments, in file order

*Lines 1-3: missing.*

### Line 4 (from [197])

````python
results/docs_eval/<set>__<bundle>.json). A cache is used only if it was made by the bundle being reported (same
````

*Lines 5-33: missing.*

### Lines 34-40 (from [833])

````python
import argparse
import ast
import json
import os
import re
import sys
from collections import defaultdict
````

*Line 41: missing.*

### Line 42 (from [833])

````python
import numpy as np
````

*Lines 43-48: missing.*

### Lines 49-50 (from [824])

````python
LIKELY = {"likely AI-generated", "very likely AI-generated"}
POSSIBLY = LIKELY | {"possibly AI-generated / AI-assisted"}
````

*Line 51: missing.*

### Lines 52-53 (from [824])

````python
LOCAL = {"desklib": "Desklib v1.01 (run here)", "openai-roberta": "OpenAI RoBERTa (run here)"}
NAMES = {"OriginalityAI": "Originality.ai", "Quil": "Quill.org", "HFOpenAI": "OpenAI/RoBERTa (HF, 2023 run)", **LOCAL}
````

*Lines 54-59: missing.*

### Lines 60-175 (from [197], [801], [805])

````python
    ("Human_Data/HewlettStudentEssay_GPTsimplify_88", -1, "8th-grade essays simplified by GPT-4"),
    ("GPT_Data/CollegeEssay_gpt3_31", 1, "ChatGPT college admission essays"),
    ("GPT_Data/CollegeEssay_gpt3PromptEng_31", 1, "ChatGPT college essays after a 'use literary language' self-edit"),
    ("GPT_Data/CS224N_gpt3_145", 1, "ChatGPT abstracts"),
    ("GPT_Data/CS224N_gpt3PromptEng_145", 1, "ChatGPT abstracts after a 'technical language' self-edit"),
]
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


class Ours:
    """Our cached document results for one set, checked against the bundle being reported."""

    def __init__(self, set_name, bundle):
        from eval_docs import fingerprint
        tag = os.path.basename(os.path.normpath(bundle))
        p = f"{ROOT}/results/docs_eval/{set_name}__{tag}.json"
        self.ok = os.path.exists(p)
        if not self.ok:
            return
        d = json.load(open(p))
        if d.get("fingerprint") != fingerprint(bundle):
            raise SystemExit(f"{p} was made by another bundle than {bundle}: re-run eval_docs.py --set {set_name}")
        self.docs, self.complete = d["docs"], "summary" in d

    def get(self, did):
        r = self.docs.get(did)
        if r is None or r.get("logit") is None:
            return None  # not scored yet, or too little prose for a verdict
        return r

    def unscorable(self, ids):
        return sum(1 for i in ids if i in self.docs and self.docs[i].get("logit") is None)

    def missing(self, ids):
        return sum(1 for i in ids if i not in self.docs)


PARTIAL = {}  # (set, detector) -> "n/N" for locally run detectors that have not finished a set


def local_baselines(set_name):
    """Scores of the detectors run here (run_baselines.py). A cache without its completion mark is still used, but
    its columns are labelled partial in the Markdown."""
    out = {}
    for det in LOCAL:
        p = f"{ROOT}/results/bench/baseline_{det}__{set_name}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            docs = d.get("docs", d)
            out[det] = {k: v["score"] for k, v in docs.items()}
            if not d.get("complete"):
                PARTIAL[(set_name, det)] = len(docs)
    return out


def det_name(det, set_name):
    n = PARTIAL.get((set_name, det))
    return NAMES.get(det, det) + (f" (partial: {n} documents so far)" if n is not None else "")


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    m = ~np.isnan(s)
    if len(set(y[m])) < 2:
        return None
    return float(roc_auc_score(y[m], s[m]))


def rate(flags):
    """(share, n) over the decided items; None share when there are none."""
    f = [x for x in flags if x is not None]
    return (float(np.mean(f)) if f else None, len(f))


ESSAY_THR = {}  # the reported bundle's school-essay profile thresholds {fpr: logit}; empty if it has none


def load_profile(bundle):
    import pickle
    with open(os.path.join(bundle, "model.pkl"), "rb") as fh:
        m = pickle.load(fh)
    ESSAY_THR.clear()
    ESSAY_THR.update(getattr(m, "profile_thresholds", {}).get("school_essay", {}))


def ours_flag(rec, rule):
    if rec is None:
        return None
    if rule.startswith("essay "):  # strict '>' as in AIDetector.verdict
        return rec["logit"] > ESSAY_THR[0.01 if rule == "essay likely" else 0.05]
    return rec["verdict"] in (LIKELY if rule == "likely" else POSSIBLY)


def essay_rates(recs):
    """{"ours_essay_likely": (share, n), "ours_essay_possibly": ...} with the school-essay thresholds, if any."""
    if not ESSAY_THR:
        return {}
    return {f"ours_essay_{r}": rate([ours_flag(x, f"essay {r}") for x in recs]) for r in ("likely", "possibly")}


def status(o, ids):
    miss, uns = o.missing(ids), o.unscorable(ids)
    return {"n": len(ids), "scored_by_us": len(ids) - miss - uns, "not_yet_scored": miss, "too_little_prose": uns}


def compare_bias(o):
    from raw_dataset_loaders import _p
````

*Lines 176-228: missing.*

### Line 229 (from [801])

````python
def compare_bench2026(o):
````

*Lines 230-273: missing.*

### Line 274 (from [801])

````python
def compare_humdet(o):
````

*Lines 275-318: missing.*

### Line 319 (from [801])

````python
def gede_train_groups(corpora):
````

*Lines 320-336: missing.*

### Line 337 (from [801])

````python
def compare_gede(o, train_groups):
````

*Lines 338-385: missing.*

### Lines 386-485 (from [801], [805], [833])

````python
def compare_heldout_essays(o, set_name):
    """asap / persuade / ellipse: our verdicts and the locally run detectors on the same essays."""
    from eval_docs import load_set
    loc = local_baselines(set_name)
    items = [(did, meta) for did, _, meta in load_set(set_name)]
    out = {**status(o, [d for d, _ in items]), "complete": o.complete, "groups": {}}
    groups = defaultdict(list)
    for did, meta in items:
        lab = meta["label"]
        key = ("human" if lab == 0 else "AI") + ("" if set_name not in ("asap", "kaggle") or lab == 0
                                                 else f" ({meta['generator']})")
        groups[key].append(did)
        groups["human, all" if lab == 0 else "AI, all"].append(did)
    for key, ids in sorted(groups.items()):
        recs = [o.get(i) for i in ids]
        g = {"n": len(ids), "ours_likely": rate([ours_flag(r, "likely") for r in recs]),
             "ours_possibly": rate([ours_flag(r, "possibly") for r in recs]), **essay_rates(recs)}
        for det, s in loc.items():
            g[det] = rate([s[i] > 0.5 if i in s else None for i in ids])
        out["groups"][key] = g
    y = [m["label"] for _, m in items]
    if len(set(y)) == 2:
        out["auroc"] = {"ours": auroc(y, [o.get(d)["logit"] if o.get(d) else np.nan for d, _ in items]),
                        **{det: auroc(y, [s.get(d, np.nan) for d, _ in items]) for det, s in loc.items()}}
        hum = groups["human, all"]
        for key, ids in out["groups"].items():  # each AI group against all of the set's human essays
            if key.startswith("AI (") and ids["n"]:
                sel = hum + groups[key]
                lab = [0] * len(hum) + [1] * len(groups[key])
                ids["auroc"] = {"ours": auroc(lab, [o.get(d)["logit"] if o.get(d) else np.nan for d in sel]),
                                **{det: auroc(lab, [s.get(d, np.nan) for d in sel]) for det, s in loc.items()}}
                if set_name == "kaggle":  # humans and generators cover the five prompts in different proportions
                    ids["auroc_within_prompt"] = within_prompt(o, loc, groups[key], hum, dict(items))
    return out


def within_prompt(o, loc, ai, hum, meta):
    """Each prompt's AI essays against that prompt's human essays, averaged with the AI essays' weights; prompts with
    fewer than 10 human essays are left out."""
    res = {}
    for det in ("ours", *loc):
        def sc(d):
            if det == "ours":
                r = o.get(d)
                return r["logit"] if r else np.nan
            return loc[det].get(d, np.nan)
        num = den = 0.0
        for p in sorted({meta[d]["subset"] for d in ai}):
            a = [d for d in ai if meta[d]["subset"] == p]
            h = [d for d in hum if meta[d]["subset"] == p]
            v = auroc([0] * len(h) + [1] * len(a), [sc(d) for d in h + a]) if len(h) >= 10 else None
            if v is not None:
                num, den = num + len(a) * v, den + len(a)
        res[det] = num / den if den else None
    return res


def compare_fewshot(o, oh):
    """Few-shot student imitations by local models (eval_docs.py --set fewshot) against the human essays of the
    persuade set (its frozen ids): the same AI and human essays for us and every locally run detector that scored
    both sets."""
    from eval_docs import load_set
    ai = [(did, meta) for did, _, meta in load_set("fewshot")]
    hum = json.load(open(f"{ROOT}/data/processed/eval_persuade_ids.json"))
    loc_ai, loc_h = local_baselines("fewshot"), local_baselines("persuade")
    sc = {det: {**loc_h[det], **loc_ai[det]} for det in loc_ai if det in loc_h}
    out = {**status(o, [d for d, _ in ai]), "humans": status(oh, hum), "complete": o.complete and oh.complete,
           "groups": {}}

    def rec(d):
        return (o if d.startswith("fewshot:") else oh).get(d)
    groups = defaultdict(list)
    for did, meta in ai:
        groups[f"AI ({meta['generator']})"].append(did)
        groups["AI, all"].append(did)
    for key, ids in [*sorted(groups.items()), ("human (PERSUADE)", hum)]:
        recs = [rec(i) for i in ids]
        g = {"n": len(ids), "ours_likely": rate([ours_flag(r, "likely") for r in recs]),
             "ours_possibly": rate([ours_flag(r, "possibly") for r in recs]), **essay_rates(recs)}
        for det, s in sc.items():
            g[det] = rate([s[i] > 0.5 if i in s else None for i in ids])
        if key.startswith("AI"):
            sel, lab = hum + ids, [0] * len(hum) + [1] * len(ids)
            g["auroc"] = {"ours": auroc(lab, [rec(d)["logit"] if rec(d) else np.nan for d in sel]),
                          **{det: auroc(lab, [s.get(d, np.nan) for d in sel]) for det, s in sc.items()}}
        out["groups"][key] = g
    return out


SLOP = f"{RAW}/frontier/pablocaeg_sloptotal/tests/eval/slopbench"
# the supervised classifiers among SlopTotal's engines: their score is the classifier's P(AI), whose own rule is 0.5
# (the statistical engines, ReMoDetect and SlopTotal's Binoculars / Fast-DetectGPT rescalings have no such rule and
# appear in the AUROC table only)
SLOP_RATE_ENGINES = ["TMR Detector", "Desklib DeBERTa", "Fakespot", "SuperAnnotate", "E5-Small", "BERT-tiny RAID",
                     "ChatGPT Detector", "OpenAI Detector"]
SLOP_CAL, SLOP_OLD = "SlopTotal, calibrated (held-out)", "SlopTotal, pre-calibration"
SLOP_SOURCES = {"essay-toefl": "TOEFL essays", "essay-hewlett": "US 8th-grade essays", "essay-college": "college essays"}


def compare_slop(o):
````

*Lines 486-555: missing.*

### Line 556 (from [801])

````python
def toefl_pangram():
````

*Lines 557-573: missing.*

### Lines 574-580 (from [129], [139], [801])

````python
def compare_flagged_ellipse(o):
    """Sukhanov 2026 ("Fixed by AI, Flagged as AI", Dek0rta/flagged): per-essay scores of 9 open detectors on
    ELLIPSE's train file. On the essays of our ELLIPSE evaluation set that come from that file (joined by
    text_id_kaggle), the share each detector flags at the paper's cuts (default 0.5; 1% / 5% FPR on 3,000 native
    PERSUADE essays) next to ours. The paper scored the raw text; we score it with Generic_* placeholders filled."""
    import zlib
    import pandas as pd
````

*Lines 581-601: missing.*

### Line 602 (from [801])

````python
def pct(x, nd=1):
````

*Lines 603-606: missing.*

### Lines 607-760 (from [119], [139], [144], [801], [805], [824], [833], [846])

````python
def flag_incomplete(sec):
    return "" if sec.get("complete") else " **INCOMPLETE: scoring still running; numbers below are partial.**"


def markdown(res, tag):
    L = [f"# Same-item comparison with other detectors ({tag})", "",
         "Generated by `scripts/bench_compare.py`. Every comparison uses the **same documents** the other detectors were "
         "run on, scored whole through our production API. Published detector outputs are as old as the runs that made "
         "them (dates below); Desklib v1.01 and OpenAI's RoBERTa detector were run here on the same text, each at its "
         "default threshold of 0.5. **ours (likely)** = flagged likely or very likely AI-generated (the 1%-false-positive "
         "tier); **ours (possibly)** = also counting 'possibly AI-generated' (5% tier). Documents with fewer than 50 words "
         "of prose get no verdict from us and are left out of our rates (counts given). None of these documents were "
         "used for training unless a section says so.", ""]
    if res.get("essay_profile_thresholds"):
        L += ["**essay profile** columns: the same documents and scores with our opt-in school-essay thresholds "
              "(`--profile school_essay`), which are calibrated on all training humans and school essays (grades 6-12, "
              "English learners) instead of also holding on polished coursework. They catch more AI essays and flag more "
              "human writing outside that range; the default columns are what the detector does unless that profile is "
              "chosen.", ""]
    ess = ["ours_essay_likely", "ours_essay_possibly"] if res.get("essay_profile_thresholds") else []
    ess_hdr = ["ours, essay profile (likely)", "ours, essay profile (possibly)"] if ess else []
    b = res.get("bias")
    if b:
        dets = BIAS_DETECTORS + [d for d in LOCAL if any(d in r for r in b["subsets"].values())]
        L += ["## Student essays: Liang et al. 2023 (ChatGPT-Detector-Bias)" + flag_incomplete(b), "",
              "Detector versions: early 2023, except the two run here. Rule for the other detectors: AI if score > 0.5 "
              "(reproduces the paper's 61.22% mean false-positive rate on TOEFL essays). Human rows: share of human "
              "texts wrongly flagged (lower is better). AI rows: share detected (higher is better). GPT-edited human "
              "rows are shown as measured; whether flagging them is right depends on policy.", ""]
        hdr = ["set", "n (ours scored)", "ours (likely)", "ours (possibly)"] + ess_hdr + [det_name(d, "bias") for d in dets]
        L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for sub, row in b["subsets"].items():
            kind = {0: "human", 1: "AI", -1: "GPT-edited human"}[row["label"]]
            cells = [f"{row['description']} ({kind})", f"{row['n']} ({row['scored_by_us']})",
                     pct(row["ours_likely"]), pct(row["ours_possibly"])] + [pct(row.get(k, (None, 0))) for k in ess] + \
                [pct(row.get(d, (None, 0))) for d in dets]
            L.append("| " + " | ".join(cells) + " |")
        tp = res.get("toefl_pangram")
        if tp and tp["n"]:
            L += ["", f"Also on these TOEFL essays (texts verified identical): Pangram v3.2, in Pangram Labs' EditLens "
                      f"release (2026), scores {pct(tp['flagged'])} of {tp['n']} above 0.5 (highest score {tp['max']:.2f})."]
        L += ["", "AUROC on the paired sets (threshold-free; higher = better separation):", "",
              "| pair | ours (n used) | " + " | ".join(det_name(d, "bias") for d in dets) + " |",
              "|" + "---|" * (2 + len(dets))]
        for name, r in b["auroc"].items():
            o_ = "–" if r.get("ours") is None else f"{r['ours']:.3f} ({r['n_used_by_us']}/{r['n']})"
            L.append(f"| {name} | {o_} | " + " | ".join("–" if r.get(d) is None else f"{r[d]:.3f}" for d in dets) + " |")
        L.append("")
    for set_name, title, note in (
            ("asap", "US grades 7-10: ASAP essays (Hewlett 2012) and Claude essays on the same prompts",
             "1,000 essays from ASAP prompt sets 1, 2, 7 and 8 (US grades 7, 8 and 10, handwritten before 2012 and "
             "transcribed; entity tags such as @PERSON1 filled with ordinary names), none of them used for training (no "
             "training row shares more than three 8-word sequences with one, and those are stock phrases), plus 48 essays "
             "written here by four Claude models for the same four prompts (assistant-default, 'student voice' and "
             "'humanized' requests; never trained on). Liang et al.'s 88 Hewlett essays are left out (they are in the "
             "first section)."),
            ("persuade", "US grades 6-12: PERSUADE 2.0 essays never trained on",
             "1,000 PERSUADE 2.0 essays (written 2010-2020), none of them used for training: none shares three or more "
             "8-word sequences with a row of the essay datasets in our corpora (DAIGT, OUTFOX, ELLIPSE, GEDE, "
             "chatgpt-student-essay-study). Other corpus rows overlap a little: 10 of the essays share 3-11 sequences "
             "with a training row, all quotations of the assignment's source text or stock phrases (e.g. 'the human "
             "driver must remain alert'); one is also a test row of the HART benchmark, and one shares 21 sequences with "
             "an AI-labelled HART test row. Pangram reports 0 false positives on all 25,996 PERSUADE essays (vendor "
             "blog; not reproducible here)."),
            ("ellipse", "English learners, grades 8-12: ELLIPSE essays never trained on",
             "600 ELLIPSE essays by English-language learners, none of them used for training: none shares three or "
             "more 8-word sequences with a training row or with any row of the essay datasets in our corpora. "
             "Five of them are the originals of human essays polished by Claude among our evaluation-only rows. Pangram "
             "reports 0 false positives on 3,907 ELLIPSE essays (vendor report, 2024)."),
            ("kaggle", "US grades 6-12: the Kaggle 'LLM - Detect AI Generated Text' test essays",
             "The test essays the competition organisers (The Learning Agency Lab) released in 2024: source-based essays "
             "by US students in grades 6-12 on five PERSUADE prompts, and AI essays written few-shot from real student "
             "essays by PaLM 2, Gemini 1.0 and GPT-4 (labels as released; ULM = PaLM 2 family, LLMIT = instruction-tuned, "
             "chat-gpt = GPT-4) to look like student writing. All 2,209 released AI test essays and 1,500 of the 5,733 "
             "human ones (fixed pseudo-random sample); none is a near-copy of any row of our corpora (no row has half or "
             "more of its 8-word sequences in the essay). The competition's leaderboard was computed on the full hidden "
             "test set, most of whose AI essays were not released, so its scores are not comparable with these. "
             "Desklib v1.01's model card names RAID as its dataset and does not describe its training data further.")):
        e = res.get(set_name)
        if not e:
            continue
        dets = [d for d in LOCAL if any(d in g for g in e["groups"].values())]
        L += [f"## {title}" + flag_incomplete(e), "", note, "",
              f"Scored by us: {e['scored_by_us']} of {e['n']} ({e['too_little_prose']} with too little prose, "
              f"{e['not_yet_scored']} not yet scored).", "",
              "| " + " | ".join(["texts", "n", "ours (likely)", "ours (possibly)"] + ess_hdr +
                                [det_name(d, set_name) for d in dets]) + " |",
              "|" + "---|" * (4 + len(ess) + len(dets))]
        for key, g in e["groups"].items():
            L.append("| " + " | ".join([key, str(g["n"]), pct(g["ours_likely"]), pct(g["ours_possibly"])] +
                                       [pct(g.get(k, (None, 0))) for k in ess] + [pct(g[d]) for d in dets]) + " |")
        if e.get("auroc"):
            L += ["", "AUROC: " + ", ".join(f"{det_name(k, set_name)} {v:.3f}" for k, v in e["auroc"].items() if v is not None)]
            per = [(k, g["auroc"]) for k, g in e["groups"].items() if g.get("auroc")]
            if per:
                L += ["", "AUROC of each AI group against all human essays of the set:", "",
                      "| AI texts | " + " | ".join(det_name(d, set_name) for d in per[0][1]) + " |",
                      "|" + "---|" * (1 + len(per[0][1]))]
                L += [f"| {k} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in a.values()) + " |" for k, a in per]
            wp = [(k, g["auroc_within_prompt"]) for k, g in e["groups"].items() if g.get("auroc_within_prompt")]
            if wp:
                L += ["", "The same, within prompt (each prompt's AI essays against that prompt's human essays, weighted "
                          "by the AI essays; prompts with fewer than 10 human essays left out), since the human essays "
                          "and the generators cover the prompts in different proportions:", "",
                      "| AI texts | " + " | ".join(det_name(d, set_name) for d in wp[0][1]) + " |",
                      "|" + "---|" * (1 + len(wp[0][1]))]
                L += [f"| {k} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in a.values()) + " |" for k, a in wp]
        L.append("")
    fs = res.get("fewshot")
    if fs:
        dets = [d for d in LOCAL if any(d in g for g in fs["groups"].values())]
        L += ["## US grades 6-12: small local models imitating student essays (few-shot)" + flag_incomplete(fs), "",
              "Essays written here by four small open models (Llama 3.2 3B Instruct, Granite 4.1 3B, SmolLM3 3B and "
              "Qwen3.5 4B; 4-bit Docker Hub `ai/` builds) run as plain text completers without a chat template: three "
              "PERSUADE 2.0 essays on one prompt, then 'Essay 4:' to continue, sampled at temperature 1.0-1.6 with "
              "min-p 0.05 (`scripts/gen_fewshot.py`), the way the Kaggle organisers wrote their base-model essays, on "
              "the ten PERSUADE prompts the Kaggle test does not use. Generations that copied the example essays, had "
              "fewer than 120 words or started another essay were rejected (15 of 200). Never trained on by the "
              "detector reported here (training on them was tested and not adopted). Human side: the PERSUADE essays "
              "of the section above (all prompts; the example essays are training rows of ours, not from that set).",
              "", f"Scored by us: {fs['scored_by_us']} of {fs['n']} AI essays ({fs['too_little_prose']} with too "
              f"little prose, {fs['not_yet_scored']} not yet scored) and {fs['humans']['scored_by_us']} of "
              f"{fs['humans']['n']} human essays.", "",
              "| " + " | ".join(["texts", "n", "ours (likely)", "ours (possibly)"] + ess_hdr +
                                [det_name(d, "fewshot") for d in dets]) + " |",
              "|" + "---|" * (4 + len(ess) + len(dets))]
        for key, g in fs["groups"].items():
            L.append("| " + " | ".join([key, str(g["n"]), pct(g["ours_likely"]), pct(g["ours_possibly"])] +
                                       [pct(g.get(k, (None, 0))) for k in ess] + [pct(g[d]) for d in dets]) + " |")
        per = [(k, g["auroc"]) for k, g in fs["groups"].items() if g.get("auroc")]
        if per:
            L += ["", "AUROC of each AI group against the PERSUADE human essays:", "",
                  "| AI texts | " + " | ".join(det_name(d, "fewshot") for d in per[0][1]) + " |",
                  "|" + "---|" * (1 + len(per[0][1]))]
            L += [f"| {k} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in a.values()) + " |" for k, a in per]
        L.append("")
    sl = res.get("slop")
    if sl:
        cols = list(sl["auroc"])
        dets = ["ours", SLOP_CAL, SLOP_OLD, *sl["engines"]]
        L += ["## Student essays vs 2026 models: SlopBench (SlopTotal; scored 2026-10-01)" + flag_incomplete(sl), "",
              "SlopBench's copies of Liang et al.'s TOEFL, US 8th-grade and college essays (the same texts, whitespace "
              "aside), each paired with an essay written on 2026-10-01 by one of six 2026 models (DeepSeek-v4.1-flash, "
              "GPT-6 Luna, Qwen3.8-flash, GLM-5.3-flash, Llama-4-Maverick, Mistral-Small-2603) for the question a model "
              "inferred for the human essay, in the same register and at about the same length; plus SlopBench's essay "
              "hard cases. Other detectors: SlopTotal's ensemble and its 23 engines, per-item results published with the "
              "benchmark; every result's key carries the sha256 of the text we scored "
              f"({sl['hash_mismatch']} mismatches). SlopTotal is shown twice: **calibrated**, as it has scored since "
              "2026-10-05 (the benchmark's leave-one-source-out held-out scores; none for polished or continued texts), "
              "and the earlier **pre-calibration** ensemble. Binoculars and Fast-DetectGPT here are SlopTotal's GPT-2 "
              "re-implementations rescaled to 0-1, not the published methods. None of these texts were used for our "
              f"training. Scored by us: {sl['scored_by_us']} of {sl['n']} ({sl['too_little_prose']} with too little prose, "
              f"{sl['not_yet_scored']} not yet scored).", "",
              "AUROC (threshold-free):", "",
````

*Lines 761-775: missing.*

### Lines 776-784 (from [129], [139])

````python
    fe = res.get("flagged_ellipse")
    if fe and fe.get("n"):
        L += ["## English learners: 9 open detectors on the same ELLIPSE essays (Sukhanov 2026)" + flag_incomplete(fe), "",
              "\"Fixed by AI, Flagged as AI\" (Dek0rta/flagged, 2026) released per-essay scores of nine open detectors on "
              "ELLIPSE's train file (essays by English learners, grades 8-12). On the "
              f"{fe['n']} essays of our ELLIPSE evaluation set (never trained on) that come from that file, the share each flags at the paper's "
              "cuts: the classifier default (0.5) and the cuts that flag 1% / 5% of native PERSUADE essays; ours at "
              "our 1% tier ('likely') and 5% tier ('possibly'). The paper's detectors read the first 512 tokens of the "
              "raw text; we score the whole essay with Generic_* placeholders filled.", "",
````

*Lines 785-870: missing.*

### Lines 871-909 (from [151], [801], [805], [833])

````python
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=f"{ROOT}/bundle")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--corpora", default="", help="the bundle's training corpora (default: final_train.CORPORA)")
    ap.add_argument("--md", default=f"{ROOT}/docs/COMPARISON.md")
    args = ap.parse_args()
    load_profile(args.bundle)
    res = {"bundle": args.bundle, "essay_profile_thresholds": {str(k): v for k, v in ESSAY_THR.items()}}
    for name, fn in (("bias", compare_bias), ("humdet", compare_humdet), ("bench2026", compare_bench2026)):
        o = Ours(name, args.bundle)
        if o.ok:
            res[name] = fn(o)
    o = Ours("gedecmp", args.bundle)
    if o.ok:
        from final_train import CORPORA
        res["gedecmp"] = compare_gede(o, gede_train_groups(args.corpora.split(",") if args.corpora else CORPORA))
    for name in ("asap", "persuade", "ellipse", "kaggle"):
        o = Ours(name, args.bundle)
        if o.ok:
            res[name] = compare_heldout_essays(o, name)
            if name == "ellipse" and os.path.exists(FLAGGED):
                res["flagged_ellipse"] = compare_flagged_ellipse(o)
    o, oh = Ours("fewshot", args.bundle), Ours("persuade", args.bundle)
    if o.ok and oh.ok:
        res["fewshot"] = compare_fewshot(o, oh)
    o = Ours("slop", args.bundle)
    if o.ok:
        res["slop"] = compare_slop(o)
    res["toefl_pangram"] = toefl_pangram()
    os.makedirs(f"{ROOT}/results/bench", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/bench/comparison_{args.tag}.json", "w"), indent=1, default=str)
    md = markdown(res, args.tag)
    open(args.md, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
````

*(end of file)*

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **scripts/bench_compare.py:**
>   - ESSAY_THR / `load_profile` / `ours_flag("essay likely"/"essay possibly")` / `essay_rates`; essay-profile columns in the bias / asap / persuade / ellipse / kaggle / gedecmp improve-human tables.
>   - `compare_slop` with SLOP_CAL ("SlopTotal, calibrated (held-out)") and SLOP_OLD; rates for classifier engines at P(AI) > 0.5.
>   - `toefl_pangram()`; `compare_flagged_ellipse(o)`; `FLAGGED` path.
>   - Kaggle note (incl. Desklib's model-card statement).
>   - Per-AI-group AUROC, plus `within_prompt()` for kaggle.
>   - main runs the kaggle set and the flagged ELLIPSE comparison.

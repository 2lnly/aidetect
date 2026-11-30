# `scripts/exp_essay_weight.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Essay-weighting experiment (tested, not adopted).
* Known: 137 of 140 lines (the file ends at line 140 in its latest known state).
* Line numbers are those of the latest state the transcript shows (after every edit listed below). A fragment printed before an edit has been renumbered and has that edit applied.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Edits applied, in order

* [489] Python replace script: import `threshold_at_fpr` from detector.model (new line 33) and use it for the matched thresholds (lines 62 and 73) instead of `np.quantile`.

## Notes

* Line 26 is blank: `sed -n 26,104p` at [483] printed 78 lines starting at line 27 (the tool output trims a leading blank line); anchored by [479] `grep -n quantile` (lines 61 and 72).

## Records used

* [162] `head -30 scripts/final_run2.sh; cat scripts/extract_essays.sh | head -30; grep -n "add_argument" ...; sed -n 1,25p scripts/exp_essay_weight.py`
* [479] `grep -n "quantile" scripts/exp_essay_weight.py scripts/exp_fewshot.py ...`
* [483] `sed -n 26,104p scripts/exp_essay_weight.py; sed -n 114,175p scripts/exp_essay_weight.py`
* [489] Python replace script on scripts/exp_essay_weight.py and scripts/exp_fewshot.py, then `grep -n "threshold_at_fpr\|quantile" ...; grep -n "ESSAY_WEIGHT" -B2 -A8 scripts/train.py | head -30`

## Fragments, in file order

### Lines 1-105 (from [162], [483], [489])

````python
"""Does giving school essays more weight in training improve how the detector ranks essays?

Retrains the configuration with the training weights of essay rows (the school_essays CV family and the round-13
Claude essay batches, human and AI) multiplied by k (train.fit_eval essay_weight) and stores each variant's test and
out-of-fold scores. The summary compares every variant with the shipped model's report (--report) on the same rows:

* populations: essay_report.py's human and AI essay populations (test rows), share above each model's own default
  and school-essay thresholds;
* matched: thresholds at 1% / 5% FPR on the pooled human essays no training row comes from (Liang et al. TOEFL,
  Hewlett and college essays, EssayForum, sloptotal), each AI population's detection rate and AUROC against them;
* generalisation, the measures that decide: AUROC of the school_essays CV family's out-of-fold scores (each scored by
  fold models that saw no row of that family: a new essay population), the round-14 Claude essays on ASAP prompts no
  training row uses, and the other held-out AI texts (outside the up-weighted groups), each at the held-out
  humans' 1% FPR.

Training is deterministic within a process but not across processes, so a repeat must be its own process:
  nice -n 15 python scripts/exp_essay_weight.py --aux results/feats/assistant__qwen3-0.6b.final2.pkl --k 1,6
  nice -n 15 python scripts/exp_essay_weight.py --aux ... --k 1,6 --run-tag _r2
  python scripts/exp_essay_weight.py --summarize      # recompute the summary from the stored scores only
(k=1 is the shipped configuration retrained through this same code path, the like-for-like baseline.)
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = "/home/user/ai-detector"
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/scripts")
from detector.model import threshold_at_fpr  # noqa: E402
from essay_report import AI, HUMAN  # noqa: E402
from train import cv_family, is_essay_group  # noqa: E402

HELDOUT_HUMAN = ("TOEFL essays, non-native (Liang", "US 8th grade, Hewlett/ASAP (Liang", "College admission essays (Liang",
                 "EssayForum", "Student essays (pablocaeg")


def group(row):
    return str(row.get("group", row["source"]))


def auroc(neg, pos):
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def evaluate(rows, scores, oof, thr, pthr, held):
    """Summary of one model: scores/oof {id: logit} (test / out-of-fold), its thresholds, the held-out test ids."""
    out = {"populations": {}, "matched": {}, "generalisation": {}}
    pops = {}
    for kind, spec, lab in (("human", HUMAN, 0), ("ai", AI, 1)):
        for name, pred in spec:
            ids = [i for i in scores if rows[i]["label"] == lab and pred({**rows[i]})]
            if ids:
                pops[f"{kind}: {name}"] = (kind, name, np.array([scores[i] for i in ids]))
    for key, (kind, name, v) in pops.items():
        out["populations"][key] = {"kind": kind, "n": len(v), **{f"{t}@{f:g}": float(np.mean(v > th[f]))
                                   for t, th in (("default", thr), ("profile", pthr)) for f in (0.01, 0.05)}}
    pool = np.concatenate([v for kind, name, v in pops.values() if kind == "human" and name.startswith(HELDOUT_HUMAN)])
    qs = {f: threshold_at_fpr(pool, f) for f in (0.01, 0.05)}  # at most f of the pool above (strict '>')
    out["matched"]["pool_n"] = len(pool)
    for key, (kind, name, v) in pops.items():
        if kind == "ai":
            out["matched"][key] = {"n": len(v), "auroc_vs_pool": auroc(pool, v),
                                   **{f"tpr@pool{f:g}": float(np.mean(v > q)) for f, q in qs.items()}}
    g = out["generalisation"]
    fam = [i for i in oof if cv_family(group(rows[i])) == "school_essays"]
    g["school_essays_oof_auroc"] = auroc([oof[i] for i in fam if rows[i]["label"] == 0],
                                         [oof[i] for i in fam if rows[i]["label"] == 1])
    hh = np.array([scores[i] for i in scores if i in held and rows[i]["label"] == 0])
    q1 = threshold_at_fpr(hh, 0.01)
    for name, sel in (("r14_asap_claude", lambda r: group(r).startswith("claude_gen:r14_")),
                      ("heldout_ai_not_upweighted", lambda r: not is_essay_group(group(r))
                       and not group(r).startswith("claude_gen:r14_"))):
        v = np.array([scores[i] for i in scores if i in held and rows[i]["label"] == 1 and sel(rows[i])])
        g[name] = {"n": len(v), "tpr@heldout_human1%": float(np.mean(v > q1)), "auroc_vs_heldout_humans": auroc(hh, v)}
    return out


def summarize(res, rows, rep):
    held = set(rep["test_heldout_ids"])

    def thr(d):
        return {float(f): v for f, v in d.items()}
    res["shipped"] = {"report": rep["_path"], "thresholds": rep["thresholds"],
                      "profile_thresholds": rep["profile_thresholds"], "test_heldout": rep["test_heldout"],
                      "test_indist": rep["test_indist"],
                      **evaluate(rows, rep["test_scores"], rep["oof_scores"], thr(rep["thresholds"]),
                                 thr(rep["profile_thresholds"]["school_essay"]), held)}
    for name, v in res.items():
        if name.startswith("essay_w"):
            v.update(evaluate(rows, v["test_scores"], v["oof_scores"], thr(v["thresholds"]),
                              thr(v["profile_thresholds"]["school_essay"]), held))
            y = np.array([rows[i]["label"] for i in v["test_scores"]])
            v["test_auroc_all"] = float(roc_auc_score(y, np.array(list(v["test_scores"].values()))))


def save(res, path):
    with open(path + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(path + ".tmp", path)


````

*Lines 106-107: missing.*

### Lines 108-111 (from [162])

````python
    ap.add_argument("--aux", default="")
    ap.add_argument("--k", default="1,6")
    ap.add_argument("--run-tag", default="", help="suffix of the variant names, for a repeat run in a new process")
    ap.add_argument("--report", default=f"{ROOT}/results/reports/final_B_unweighted.json",
````

*Line 112: missing.*

### Lines 113-140 (from [162], [483])

````python
    ap.add_argument("--out", default=f"{ROOT}/results/exp/essay_weight.json")
    ap.add_argument("--summarize", action="store_true", help="only recompute the summary from the stored scores")
    args = ap.parse_args()
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    rep = json.load(open(args.report))
    rep["_path"] = os.path.relpath(args.report, ROOT)
    if not args.summarize:
        from final_train import CORPORA, feature_files
        from train import Data, fit_eval
        data = Data(",".join(CORPORA), ",".join(feature_files()), args.aux)
        tr, te = data.split_ids("train"), data.split_ids("test")
        assert set(rep["test_scores"]) == set(te), "the baseline report was made on other test rows"
        for k in [float(x) for x in args.k.split(",")]:
            name = f"essay_w{k:g}{args.run_tag}"
            if name in res:
                continue
            _, r = fit_eval(data, tr, te, (), sentence_model=False, verbose=False, essay_weight=k)
            res[name] = {k2: r[k2] for k2 in ("thresholds", "threshold_source", "profile_thresholds", "test_heldout",
                                              "test_indist", "test_scores", "oof_scores")}
            print(name, json.dumps({k2: r[k2] for k2 in ("thresholds", "test_heldout")}), flush=True)
            save(res, args.out)
    from make_results import load_rows
    summarize(res, load_rows(rep["corpora"].split(",")), rep)
    save(res, args.out)


if __name__ == "__main__":
    main()
````

*(end of file)*

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **scripts/exp_essay_weight.py:** rewritten.
>   - `evaluate(rows, scores, oof, thr, pthr, held)`: populations keyed "kind: name", matched pool of held-out human essays, and generalisation (school_essays_oof_auroc, r14_asap_claude, heldout_ai_not_upweighted).
>   - `--run-tag`, `--summarize`; default report final_B_unweighted.json.
>   - results/exp/essay_weight.json holds variants essay_w1, essay_w1_r2, essay_w3, essay_w6, essay_w6_r2, essay_w10, shipped (r3 duplicates removed).

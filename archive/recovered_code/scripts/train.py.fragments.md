# `scripts/train.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Training library: data, CV families, stack fitting, thresholds.
* Known: 104 lines; the file's length is not known.
* Line numbers are those of the latest state the transcript shows (after every edit listed below). A fragment printed before an edit has been renumbered and has that edit applied.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Edits applied, in order

* [515] Python replace script: comment above ESSAY_WEIGHT '94-95% -> 92%' -> '94-95% -> 91%' (line 65); threshold comment in fit_eval 'final model B's pooled 1% threshold flagged 5.1% of the student family' -> 'the shipped model's pooled 1% threshold flags 7.0% of the student family (51 of 732 out of fold)' (the replaced text spans lines 359-361; the words change on lines 360-361). Neither changes the line count.

## Notes

* Line 98 comes from a `grep ... | cut -c1-250` ([124]); it was not cut (shorter than the limit), but it is the middle of a docstring whose surrounding lines are missing.

## Records used

* [51] `grep -n ... scripts/train.py; grep -n "def split_ids" -A12 scripts/train.py`
* [124] `grep -n "never-seen\|never seen\|never used\|share no text\|no text with" scripts/*.py tests/*.py docs/*.md ... | cut -c1-250`
* [464] `grep -n "student writing\|school essays\|references" scripts/train.py`
* [468] `sed -n 30,45p scripts/train.py; sed -n 340,372p scripts/train.py`
* [489] Python replace script on scripts/exp_essay_weight.py and scripts/exp_fewshot.py, then `grep -n "threshold_at_fpr\|quantile" ...; grep -n "ESSAY_WEIGHT" -B2 -A8 scripts/train.py | head -30`
* [494] `sed -n 56,68p scripts/train.py`
* [515] Python replace script on README.md and scripts/train.py

## Fragments, in file order

*Lines 1-29: missing.*

### Lines 30-45 (from [464], [468])

````python
from gen_loader import claude_model  # noqa: E402

# mprobe: hidden-state probes fitted on humans vs current chat models only (detector/model.py MODERN_SOURCES)
ALL_FEATURES = {"zs", "sty", "probe", "mprobe", "lex", "aux"}  # optional extra: "seq" (token-sequence CNN, exp_seq.py)
AUDIT = f"{ROOT}/data/processed/audit.json"
# Test batches generated from training-split seeds (see audit_overlap.py): never "held out".
SEEDED_FROM_TRAIN = {"r2_opus_paraphrase"}
# human school essays (US grades 6-12, English learners, UK university, argumentative): a threshold reference set
ESSAY_SOURCES = ("ELLIPSE-Corpus", "LLM-AI-Generated-Text-Detection", "OUTFOX",
                 "Assessing-LLM-Text-Detection-in-Educational-Contexts")
# Groups of one dataset family (same authors / benchmark): kept in one CV fold, and a test group whose family has
# training rows is not counted as held out.
# (HumanizerBench is not merged: its unseen-tool test group, on source texts no training row uses, stays held out.)
# The essay sources are one family: DAIGT and OUTFOX both hold PERSUADE 2.0 essays, ELLIPSE overlaps PERSUADE, and
# GEDE has PERSUADE essays too, so as separate fold units each would be scored out of fold by a model trained on
# copies of the same population, and the school-essay thresholds would come out too lenient. Claude's round-13
````

*Lines 46-55: missing.*

### Lines 56-84 (from [51], [489], [494], [515])

````python
    for pattern, family in CV_FAMILY:
        if re.match(pattern, group):
            return family
    return group


# Training weight of school-essay rows (both classes; the essay CV family and the round-13 Claude essay batches)
# relative to balanced_weights. Tested and not adopted (scripts/exp_essay_weight.py, results/exp/essay_weight.json):
# k = 6 raised detection on the up-weighted essay datasets' own test splits, but generalised worse: AUROC of the
# school-essay family scored out of fold 0.924 -> 0.910-0.914, Claude essays on unseen ASAP prompts 94-95% -> 91%
# detected at the held-out humans' 1% FPR, held-out AI outside the essay sets slightly lower, and human essays sat
# closer to the thresholds.
ESSAY_WEIGHT = 1.0


def is_essay_group(group):
    group = str(group)
    return cv_family(group) == "school_essays" or group.startswith("claude_gen:r13_")


def essay_weighted(w, y, groups, k=ESSAY_WEIGHT):
    """w with the rows of essay groups multiplied by k, each class rescaled to its previous total mass."""
    if k == 1:
        return w
    y, w = np.asarray(y), np.asarray(w, dtype=float)
    out = w * np.where([is_essay_group(g) for g in groups], k, 1.0)
    for c in (0, 1):
        m = y == c
        if m.any():
````

*Lines 85-97: missing.*

### Line 98 (from [124])

````python
    thresholds reflect populations the model has never seen). "student_owner": the same, except that student
````

*Lines 99-211: missing.*

### Line 212 (from [51])

````python
            if i not in self.by_id and r["label"] in (0, 1, -1):
````

*Lines 213-233: missing.*

### Line 234 (from [51])

````python
        self.ids = [i for i in ids if (self.rows[i]["label"] in (0, 1) or self.rows[i].get("split") == "mixed")
````

*Lines 235-244: missing.*

### Lines 245-257 (from [51])

````python
    def split_ids(self, split):
        lab = (-1,) if split == "mixed" else (0, 1)
        return [i for i in self.ids if self.rows[i].get("split", "train") == split and self.rows[i]["label"] in lab
                and not (split == "train" and (i in self.drop_train or i in self.nonprose))]

    def heldout_mask(self, test_ids, train_ids):
        """True for test rows that measure transfer: no training rows share their CV group family and they were
        not generated from training text. Other test rows are in-distribution splits of training datasets."""
        tg = {heldout_family(self.rows[i].get("group", self.rows[i]["source"])) for i in train_ids}
        return np.array([heldout_family(self.rows[i].get("group", self.rows[i]["source"])) not in tg and
                         self.rows[i]["subset"] not in SEEDED_FROM_TRAIN for i in test_ids], bool)

    def feature_names(self, features="all"):
````

*Lines 258-311: missing.*

### Lines 312-321 (from [489])

````python

def fit_eval(data, train_ids, test_ids=(), mixed_ids=(), features="all", meta="lgbm", folds=5,
             sentence_model=True, verbose=True, drop=(), cv="family", essay_weight=ESSAY_WEIGHT):
    """Cross-fit the stack on train_ids; return (detector, report). drop: feature names left out;
    cv: fold unit (cv_unit); essay_weight: see ESSAY_WEIGHT."""
    log = print if verbose else (lambda *a, **k: None)
    feat_names, use = data.feature_names(features)
    feat_names = [n for n in feat_names if n not in set(drop)]
    probe_keys = data.probe_keys if use & {"probe", "mprobe"} else []
    log(f"train {len(train_ids)}  test {len(test_ids)}  mixed {len(mixed_ids)}  "
````

*Lines 322-339: missing.*

### Lines 340-372 (from [464], [468], [515])

````python
            oof_l1[n][te] = v
    oof_l1 = dict(oof_l1)

    def matrix(X, L1, idx=None):
        cols = []
        for n in feat_names:
            v = (X if n in X else L1)[n]
            cols.append(v if idx is None else v[idx])
        return np.column_stack(cols).astype(float)

    # out-of-fold meta scores
    oof_meta = np.zeros(len(ytr))
    for tr, te in fold_idx:
        m = fit_meta(make_meta(meta), matrix(Xtr, oof_l1, tr), ytr[tr], wtr[tr])
        oof_meta[te] = meta_decision(m, matrix(Xtr, oof_l1, te))

    det = StackedDetector(feat_names, probe_keys, meta)
    det.fit(Xtr, Ttr, ytr, srctr, Htr, oof_l1, wtr, Atr, groups=gtr)
    # Operating points: the target FPR on all training humans AND on pre-ChatGPT student writing AND on school
    # essays (out of fold, i.e. as populations the model has not seen), whichever threshold is highest. Pooled
    # thresholds alone are set by the many easy human texts: the shipped model's pooled 1% threshold flags 7.0% of the
    # student family (51 of 732 out of fold).
    essays = (ytr == 0) & np.isin(srctr, list(ESSAY_SOURCES))
    # The "school_essay" profile (opt-in, for grade 6-12 and English-learner essays) drops the student-writing
    # reference, whose polished coursework (theses, lab and project reports) sets the default thresholds.
    det.set_calibration(oof_meta, ytr, ytr == 0, wtr,
                        references={"student writing": (ytr == 0) & (srctr == "student_academic"), "school essays": essays},
                        profiles={"school_essay": {"school essays": essays}})
    log("thresholds", det.thresholds, det.threshold_source)
    log("school_essay profile thresholds", det.profile_thresholds, det.profile_source)
    # Which training humans set the thresholds: per subset, the share of out-of-fold human scores above each
    # threshold. A subset far above the nominal rate is either a genuinely hard population or mislabelled data
    # (as RaidarLLMDetect News was), and should be looked at before the thresholds are trusted.
````

*Line 373 onwards: missing (length of the file unknown).*

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **scripts/train.py:**
>   - CV_FAMILY gains `(r"fewshot_gen:", "school_essays")`.
>   - `ESSAY_WEIGHT = 1.0` (tested 6, not adopted; comment explains).
>   - `is_essay_group(group)`; `essay_weighted(w, y, groups, k)`.
>   - `fit_eval(..., essay_weight=ESSAY_WEIGHT)` with `wtr = essay_weighted(balanced_weights(ytr, gtr), ytr, gtr, essay_weight)`; the report records essay_weight.

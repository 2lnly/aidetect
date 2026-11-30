# `scripts/exp_fewshot.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Few-shot student-imitation training experiment (tested, not adopted).
* Known: 4 lines; the file's length is not known.
* Line numbers are those of the latest state the transcript shows (after every edit listed below). A fragment printed before an edit has been renumbered and has that edit applied.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Edits applied, in order

* [489] Python replace script: `from detector.model import threshold_at_fpr` inserted before `from exp_essay_weight import evaluate`; `np.quantile` replaced by `threshold_at_fpr` in the matched thresholds and the oracle TPR (previously lines 57 and 114).
* [784] Edit: the docstring gains the 'Result (2026-10-28 ...): not adopted' paragraph (5 lines), so every line after it moves down by 5 (commit [910] lists exp_fewshot.py as +5 lines). Line numbers here assume the docstring precedes line 29, as a module docstring holding the usage lines (`python scripts/exp_fewshot.py ...`) does.

## Notes

* Before [489] (record [479], `grep -n quantile`): line 57 was `    qs = {f: float(np.quantile(hum, 1 - f)) for f in (0.01, 0.05)}` and line 114 used `np.quantile(s[y == 0], 0.99)` for the oracle TPR.

## Records used

* [479] `grep -n "quantile" scripts/exp_essay_weight.py scripts/exp_fewshot.py ...`
* [489] Python replace script on scripts/exp_essay_weight.py and scripts/exp_fewshot.py, then `grep -n "threshold_at_fpr\|quantile" ...; grep -n "ESSAY_WEIGHT" -B2 -A8 scripts/train.py | head -30`
* [784] Edit tool call on scripts/exp_fewshot.py
* [910] `git commit` of the few-shot work (commit 6b08830, `git show --stat`)

## Fragments, in file order

*Lines 1-33: missing.*

### Lines 34-35 (from [489])

````python
from detector.model import threshold_at_fpr  # noqa: E402
from exp_essay_weight import evaluate  # noqa: E402
````

*Lines 36-62: missing.*

### Line 63 (from [489])

````python
    qs = {f: threshold_at_fpr(hum, f) for f in (0.01, 0.05)}  # at most f of the humans above (strict '>')
````

*Lines 64-119: missing.*

### Line 120 (from [489])

````python
                                          "tpr@1%fpr(oracle)": float(np.mean(s[y == 1] > threshold_at_fpr(s[y == 0], 0.01))),
````

*Line 121 onwards: missing (length of the file unknown).*

### Position unknown: Module docstring, part (after the Edit at [784]; its line numbers are not in the transcript, before line 34) (from [784])

````python
Training is not bit-reproducible across processes: run each repeat as its own process.

Result (2026-10-28, 185 few-shot rows, two runs; results/exp/fewshot.json): not adopted. The four Kaggle base-model
generators did not improve (mean AUROC 0.814 -> 0.811, 0.813 -> 0.812), the 'likely' threshold rose (held-out
detection at it 66.2 -> 63.0%, 71.0 -> 68.4%), and the school-essay profile flagged more of Liang et al.'s TOEFL
essays (4 -> 9 and 4 -> 8 of 76 chunks at 'possibly').

  python scripts/exp_fewshot.py
````

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **scripts/exp_fewshot.py:** variants base / fewshot; `kaggle_summary` with `within_prompt_auroc`; standard_heldout; `evaluate()` with fewshot rows excluded from the OOF metric; `essay_weight=1.0`.

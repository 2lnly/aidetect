# `tests/test_essays.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Tests for the school-essay round (no language model loaded).
* Known: 58 lines; the file's length is not known.
* Line numbers are those of the latest state the transcript shows (after every edit listed below). A fragment printed before an edit has been renumbered and has that edit applied.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Edits applied, in order

* [880] Edit: test_slopbench_and_extra_comparisons_join also checks the `fewshot` set and bench_compare.compare_fewshot (10 lines after line 104); later lines move down by 10.

## Notes

* Lines 105-106 (before [880]) are blank: `sed -n 89,106p` at [875] printed 16 lines ending with the `assert len(k) == 3709 ...` line (the trailing blank lines were trimmed), and `def test_essay_weighted` was line 107 ([871]).

## Records used

* [871] `grep -n "^def test_" tests/test_essays.py; ...; tail -20 tests/test_essays.py`
* [875] `sed -n 1,19p tests/test_essays.py; sed -n 89,106p tests/test_essays.py`
* [880] Edit tool call on tests/test_essays.py

## Fragments, in file order

### Lines 1-20 (from [871], [875])

````python
"""Checks for the school-essay round: placeholder filling, ASAP decoding/tags, held-out rules, comparison helpers.
No language model is loaded.

  /opt/aienv/bin/python -I tests/test_essays.py
"""
import gzip
import json
import os
import re
import sys
import tempfile

import numpy as np

ROOT = "/home/user/ai-detector"
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/scripts")


def test_fill_placeholders_consistent_and_complete():
````

*Lines 21-32: missing.*

### Line 33 (from [871])

````python
def test_asap_fill_and_key():
````

*Lines 34-43: missing.*

### Line 44 (from [871])

````python
def test_asap_lines_decode_cp1252_and_utf8():
````

*Lines 45-56: missing.*

### Line 57 (from [871])

````python
def test_fill_brackets_only_known_placeholders():
````

*Lines 58-64: missing.*

### Line 65 (from [871])

````python
def test_cv_family_and_heldout_family():
````

*Lines 66-80: missing.*

### Line 81 (from [871])

````python
def test_comparison_rate_and_auroc_helpers():
````

*Lines 82-88: missing.*

### Lines 89-117 (from [871], [875], [880])

````python
def test_slopbench_and_extra_comparisons_join():
    import bench_compare as bc
    o = object.__new__(bc.Ours)
    o.ok, o.docs, o.complete = True, {}, False
    r = bc.compare_slop(o)  # every SlopBench result must be for exactly the text we score (sha256 in its key)
    assert r["hash_mismatch"] == 0 and r["n"] == 811 and r["not_yet_scored"] == 811
    assert r["rates"]["human: TOEFL essays"]["n"] == 91 and r["auroc"]["all essays: human vs AI counterparts"]["n"] == (249, 249)
    tp = bc.toefl_pangram()
    assert tp["n"] == 91 and tp["flagged"] == (0.0, 91)
    ell = json.load(open(f"{ROOT}/data/processed/eval_ellipse_ids.json"))
    o.docs = {i: {"logit": -3.0, "verdict": "likely human-written"} for i in ell}
    f = bc.compare_flagged_ellipse(o)
    assert f["n"] > 0 and f["ours_likely"] == (0.0, f["n"]) and set(f["detectors"]) >= {"desklib_2025", "binoculars"}
    from eval_docs import load_set
    k = list(load_set("kaggle"))  # frozen selection: every released AI test essay and 1,500 human ones
    assert len(k) == 3709 and sum(m["label"] for _, _, m in k) == 2209 and len({i for i, _, _ in k}) == 3709
    fs = list(load_set("fewshot"))  # accepted generations only, all AI, against the frozen PERSUADE humans
    assert len(fs) == 185 and all(m["label"] == 1 for _, _, m in fs) and len({i for i, _, _ in fs}) == 185
    hum = json.load(open(f"{ROOT}/data/processed/eval_persuade_ids.json"))
    o.docs = {**{i: {"logit": 2.0, "verdict": "inconclusive (within the range of human writing)"} for i, _, _ in fs},
              **{i: {"logit": -3.0, "verdict": "likely human-written"} for i in hum}}
    oh = object.__new__(bc.Ours)
    oh.ok, oh.docs, oh.complete = True, o.docs, True
    r = bc.compare_fewshot(o, oh)
    assert r["n"] == 185 and r["humans"]["n"] == 1000 and r["groups"]["AI, all"]["auroc"]["ours"] == 1.0
    assert r["groups"]["AI, all"]["ours_possibly"] == (0.0, 185) and r["groups"]["human (PERSUADE)"]["n"] == 1000


def test_essay_weighted():
````

*Lines 118-151: missing.*

### Line 152 (from [871])

````python
def test_profile_thresholds():
````

*Lines 153-201: missing.*

### Line 202 (from [871])

````python
def test_detector_applies_profile():
````

*Lines 203-241: missing.*

### Line 242 (from [871])

````python
def test_server_profile():
````

*Lines 243-263: missing.*

### Line 264 (from [871])

````python
def test_cli_profile():
````

*Line 265 onwards: missing (length of the file unknown).*

### Position unknown: The last 20 lines of the file (`tail -20` at [871], before the Edit at [880], which only touched line 104; their line numbers were not printed) (from [871])

````python
                cli.main()
            assert stub.calls == ["school_essay"]
            sys.argv = ["cli", "--profile", "college", p]
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                try:
                    cli.main()
                    raise AssertionError("unknown profile accepted")
                except SystemExit as e:
                    assert e.code == 2
            assert "unknown profile" in err.getvalue() and stub.calls == ["school_essay"]
    finally:
        cli.AIDetector, sys.argv = saved_cls, saved_argv


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
````

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **tests/test_essays.py:** 12 tests, all pass, including:
>   - profile thresholds (new fixture where the essay reference binds);
>   - detector applies profile (stub scorer);
>   - server and CLI profile, including "default";
>   - essay_weighted;
>   - slopbench/pangram/flagged/kaggle joins;
>   - cv_family for fewshot_gen.

# `scripts/eval_docs.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Whole-document evaluation sets and their cached scores.
* Known: 187 of 302 lines (the file ends at line 302 in its latest known state).
* Line numbers are those of the latest state the transcript shows (after every edit listed below). A fragment printed before an edit has been renumbered and has that edit applied.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Edits applied, in order

* [144] Python replace script: the comment of the persuade/ellipse branch rewritten ('no row of the essay datasets comes from', 3 lines -> 5), so lines after it move down by 2.
* [740] Python replace script: new `fewshot` set (9 lines) inserted before the `kaggle` branch, and 'fewshot' added to the by-subset summary keys (1 line -> 2).

## Notes

* Line 200 (before [144]; 211 now) is blank: `sed -n 120,200p` at [46] printed 80 lines, the tool output trimming the trailing blank line (line 143 = the persuade/ellipse branch, as [139] shows).
* The import list (lines 12-26) comes from `grep -n "^import\|^from" | head` at [740], which stops after 10 matches: lines 19 and 22-25 are not import lines and are not shown, and later import lines, if any, were cut by `head`.
* End of file: `sed -n 225,300p` at [730] stopped at `main()` (line 292 then, 302 now).

## Records used

* [46] `sed -n 120,200p scripts/eval_docs.py`
* [139] Python replace script on scripts/bench_compare.py, then `sed -n 143,146p scripts/eval_docs.py`
* [144] Python replace script on scripts/bench_compare.py and scripts/eval_docs.py, then `sed -n 143,150p scripts/eval_docs.py`
* [726] `sed -n 1,60p scripts/eval_docs.py | grep -n "def load_set\|elif name ==\|if name =="; grep -n "SETS\|choices" scripts/eval_docs.py`
* [730] `sed -n 225,300p scripts/eval_docs.py`
* [736] `sed -n 57,62p scripts/eval_docs.py; grep -n "add_argument" scripts/eval_docs.py`
* [740] Python replace script on scripts/eval_docs.py, then `grep -n "^import\|^from" scripts/eval_docs.py | head`

## Fragments, in file order

*Lines 1-11: missing.*

### Lines 12-18 (from [740])

````python
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
````

*Line 19: missing.*

### Lines 20-21 (from [740])

````python
import numpy as np
from sklearn.metrics import roc_auc_score
````

*Lines 22-25: missing.*

### Line 26 (from [740])

````python
from detector.api import AIDetector  # noqa: E402
````

*Lines 27-28: missing.*

### Line 29 (from [726])

````python
BENCH_SETS = {"bias": "ChatGPT-Detector-Bias", "bench2026": "2026-AI-DETECTOR-BENCHMARK", "humdet": "human_detectors"}
````

*Lines 30-31: missing.*

### Lines 32-33 (from [726])

````python
def load_set(name):
    if name == "ib":  # round-1 collection plus the git-dated round-2 extension, if built
````

*Lines 34-38: missing.*

### Line 39 (from [726])

````python
    elif name == "fullia":
````

*Lines 40-44: missing.*

### Line 45 (from [726])

````python
    elif name == "textbook":  # scripts/build_textbook_eval.py
````

*Lines 46-48: missing.*

### Line 49 (from [726])

````python
    elif name in BENCH_SETS:  # ids: <set>:<subset>:<position of the item in its subset's file>
````

*Lines 50-51: missing.*

### Line 52 (from [726])

````python
        for d in LOADERS[BENCH_SETS[name]]():
````

*Lines 53-56: missing.*

### Lines 57-71 (from [736], [740])

````python
    elif name == "fewshot":  # scripts/gen_fewshot.py: local models continuing three student essays (raw completion)
        # whole accepted generations, as written; the few-shot experiment trained on one chunk of each (not adopted)
        import glob
        for p in sorted(glob.glob(f"{ROOT}/data/raw/fewshot_gen/*/*.json")):
            d = json.load(open(p))
            if not d["meta"]["rejected"]:
                gen = d["meta"]["generator"]
                yield f"fewshot:{gen}:{os.path.basename(p)[:-5]}", d["text"], {
                    "label": 1, "subset": gen, "generator": gen, "prompt": d["meta"]["prompt_name"]}
    elif name == "kaggle":  # the Kaggle "LLM - Detect AI Generated Text" test essays released by the organisers
        # Grades 6-12 source-based essays (PERSUADE prompts 2-6) and AI essays written few-shot from student essays by
        # PaLM 2, Gemini 1.0 and GPT-4 (scrosseye/AI-Detection-Student-Writing). Every AI essay and 1,500 human essays
        # (crc32 order) that are not near-copies of a corpus row: no corpus row has half or more of its 8-word
        # shingles in the essay (shared quotations of the prompts' source texts are not copies). The selection is
        # frozen in data/processed/eval_kaggle_ids.json the first time (the check reads every corpus, ~5 minutes).
````

*Lines 72-128: missing.*

### Lines 129-211 (from [46], [139], [144])

````python
            if not a["answer"]:
                continue  # AAE human essays are not redistributed
            mode = "human" if a["is_human"] else re.sub(r"-\d+$", "", a["prompt_mode"] or "")
            lab = 0 if a["is_human"] else (-1 if mode in ("improve-human", "rewrite-human") else 1)
            yield f"gedecmp:{i}", a["answer"], {"label": lab, "subset": f"{a['dataset']}/{mode}",
                                                "generator": a["model"], "question": f"gede:{a['dataset']}:{a['question_id']}"}
    elif name == "asap":  # ASAP-AES human essays (sets 1, 2, 7, 8; 250 per set) + round-14 Claude essays on the same prompts
        from raw_dataset_loaders import asap_key, load_asap
        import zlib
        from gen_loader import load_generated
        liang = {asap_key(d["document"]) for d in json.load(open(
            f"{ROOT}/data/raw/ChatGPT-Detector-Bias/Data_and_Results/Human_Data/HewlettStudentEssay_real_88/data.json"))}
        per = {}
        for d in sorted(load_asap(), key=lambda d: zlib.crc32(d["meta"]["essay_id"].encode())):
            if d["meta"]["raw_key"] in liang or per.get(d["subset"], 0) >= 250:
                continue  # Liang et al.'s 88 Hewlett essays are scored in the "bias" set
            per[d["subset"]] = per.get(d["subset"], 0) + 1
            yield f"asap:{d['subset']}:{d['meta']['essay_id']}", d["text"], {"label": 0, "subset": d["subset"],
                                                                             "generator": None}
        for d in load_generated():
            if d["batch"].startswith("r14_") and d["batch"].endswith("_asap"):
                yield f"asap:{d['batch']}:{d['id'].rsplit(':', 1)[1]}", d["text"], {
                    "label": 1, "subset": d["batch"], "generator": d["generator"], "style": d.get("style")}
    elif name in ("persuade", "ellipse"):  # 1,000 / 600 essays that no row of the essay datasets comes from
        # "Comes from": shares 3+ 8-word shingles with a row of the indexed essay datasets below (other corpora, such
        # as HART's PERSUADE essays and Claude-polished ELLIPSE essays, are not indexed). The selection is frozen in
        # data/processed/eval_<name>_ids.json the first time, so later corpora (and later models) are compared on the
        # same essays; a frozen essay must still not come from any indexed row.
        import zlib
        from build_essays import Index, fill_placeholders, shingles
        frozen_path = f"{ROOT}/data/processed/eval_{name}_ids.json"
        frozen = set(json.load(open(frozen_path))) if os.path.exists(frozen_path) else None
        from final_train import CORPORA
        from raw_dataset_loaders import LOADERS, load_ellipse_test
        idx = Index()
        for cf in sorted(set(CORPORA) | {f"{ROOT}/data/processed/corpus_essays.jsonl"}):
            for line in open(cf):
                r = json.loads(line)
                if r["source"] in ("LLM-AI-Generated-Text-Detection", "OUTFOX", "ELLIPSE-Corpus",
                                   "Assessing-LLM-Text-Detection-in-Educational-Contexts", "chatgpt-student-essay-study"):
                    idx.add(r["id"], shingles(r["text"]))
        if name == "persuade":
            src = (d for d in LOADERS["LLM-AI-Generated-Text-Detection"]()
                   if d["label"] == "human" and (d["meta"].get("source") == "persuade_corpus"))
            want, sub_of = 1000, (lambda d: d["meta"].get("prompt_name"))
        else:
            src = (d for d in [*LOADERS["ELLIPSE-Corpus"](), *load_ellipse_test()])
            want, sub_of = 600, (lambda d: f"grade {d['meta'].get('grade')}")
        cands = sorted(src, key=lambda d: zlib.crc32(d["text"][:300].encode()))
        chosen = []
        for d in cands:
            did = f"{name}:{zlib.crc32(d['text'].encode()):08x}"
            if frozen is not None and did not in frozen:
                continue
            text = fill_placeholders(d["text"], zlib.crc32(d["text"][:200].encode()))[0]
            if frozen is None and len(text.split()) < 150:
                continue
            if idx.hits(shingles(text), min_shared=3):
                if frozen is not None:
                    raise SystemExit(f"{did} of the frozen {name} set now shares text with a corpus row")
                continue
            chosen.append(did)
            yield did, text, {"label": 0, "subset": sub_of(d), "generator": None}
            if frozen is None and len(chosen) == want:
                break
        if frozen is None:
            json.dump(chosen, open(frozen_path, "w"))
        elif len(chosen) != len(frozen):
            raise SystemExit(f"{len(frozen) - len(chosen)} essays of the frozen {name} set were not found")
    elif name == "splice":
        for l in open(f"{ROOT}/data/processed/splice_eval.jsonl"):
            d = json.loads(l)
            yield d["id"], d["text"], {"label": -1, "ai_spans": d["ai_spans"]}
    else:
        raise ValueError(name)


def save(path, obj, **kw):
    """Write the cache atomically: a kill during the write must not leave a truncated file behind."""
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, **kw)
    os.replace(path + ".tmp", path)

````

*Lines 212-222: missing.*

### Lines 223-225 (from [736])

````python
    ap.add_argument("--set", required=True)
    ap.add_argument("--bundle", default=f"{ROOT}/bundle")
    ap.add_argument("--threads", type=int, default=None)
````

*Lines 226-233: missing.*

### Lines 234-302 (from [730], [740])

````python
    if cache and not res:
        print("bundle changed since the cached run: re-scoring every document")
    t0 = time.time()
    for k, (did, text, meta) in enumerate(load_set(args.set)):
        if did in res:
            continue
        r = det.analyze(text, sentences=(args.set == "splice"))
        rec = {**meta, "n_words": r["n_words"], "prob_ai": r.get("prob_ai"), "logit": r.get("logit"),
               "verdict": r["verdict"], "frac_chunks_flagged": r.get("frac_chunks_flagged"),
               "human_percentile": r.get("human_percentile"),
               "chunk_probs": [c["prob_ai"] for c in r.get("chunks", [])]}
        if args.set == "splice":
            spans = meta["ai_spans"]
            sl, cur = [], 0
            for s in r.get("sentences", []):
                # spans index the raw text; sentences come from the normalised text, so locate them in order
                pos = text.find(s["text"], cur)
                if pos >= 0:
                    cur = pos + len(s["text"])
                if s.get("prob_ai") is None:
                    continue
                mid = pos + len(s["text"]) / 2 if pos >= 0 else -1
                inside = any(a <= mid < b for a, b in spans)
                sl.append((int(inside), s["prob_ai"]))
            rec["sentences"] = sl
        res[did] = rec
        save(path, {"fingerprint": fp, "docs": res})
        print(f"{k+1} {did}: {r['verdict']} P={r.get('prob_ai')} ({time.time()-t0:.0f}s)", flush=True)

    docs = list(res.values())
    summ = {"n_docs": len(docs), "verdicts": dict(Counter(d["verdict"] for d in docs))}
    probs = [d["prob_ai"] for d in docs if d["prob_ai"] is not None]
    summ["mean_prob_ai"] = float(np.mean(probs)) if probs else None

    def rates(sub):
        v = Counter(d["verdict"] for d in sub)
        likely = v["likely AI-generated"] + v["very likely AI-generated"]
        return {"n": len(sub), "flag_rate_likely_ai": likely / max(1, len(sub)),
                "flag_rate_possibly_or_more": (likely + v["possibly AI-generated / AI-assisted"]) / max(1, len(sub))}
    summ.update(rates(docs))
    for key in {"textbook": ("book",), "fullia": ("generator", "style"),
                **{b: ("subset",) for b in (*BENCH_SETS, "gedecmp", "asap", "persuade", "ellipse", "slop", "kaggle",
                                                  "fewshot")}}.get(args.set, ()):
        summ[f"by_{key}"] = {g: rates([d for d in docs if d.get(key) == g]) for g in sorted({d.get(key) for d in docs})}
    if args.set == "ib":
        for lab, name in ((0, "pre_chatgpt_human"), (None, "post_2022_unknown")):
            sub = [d for d in docs if d["label"] == lab]
            v = Counter(d["verdict"] for d in sub)
            summ[name] = {"n": len(sub), "verdicts": dict(v),
                          "flag_rate_likely_ai": (v["likely AI-generated"] + v["very likely AI-generated"]) / max(1, len(sub)),
                          "max_prob": max((d["prob_ai"] or 0) for d in sub) if sub else None}
    if args.set == "splice":
        pairs = [p for d in docs for p in d.get("sentences", [])]
        y = [p[0] for p in pairs]
        s = [p[1] for p in pairs]
        if len(set(y)) == 2:
            summ["sentence_auroc"] = float(roc_auc_score(y, s))
            summ["n_sentences"] = len(pairs)
        # per-document: mean prob inside vs outside the AI span
        ins = [np.mean([p[1] for p in d["sentences"] if p[0] == 1]) for d in docs if any(p[0] for p in d["sentences"])]
        out = [np.mean([p[1] for p in d["sentences"] if p[0] == 0]) for d in docs if any(not p[0] for p in d["sentences"])]
        summ["mean_sentence_prob_ai_span"] = float(np.mean(ins)) if ins else None
        summ["mean_sentence_prob_human_span"] = float(np.mean(out)) if out else None
    save(path, {"fingerprint": fp, "docs": res, "summary": summ}, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
````

*(end of file)*

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **scripts/eval_docs.py:**
>   - New sets "slop" (811 SlopBench essay items, ids slop:<id>; labels human 0, ai/humanized/paraphrased 1, polished/continued -1).
>   - "kaggle": test split; AI essays and 1,500 human (crc32 order); exclusion where a corpus row has ≥50% of its shingles in the essay. Frozen in data/processed/eval_kaggle_ids.json; fill_placeholders; meta subset = prompt name, generator, strategy.
>   - The summary grouping includes slop and kaggle.

"""MIRAGE benchmark from DetectAnyLLM (fjc2005/detectanyllm at ea82e85, `data/`, Pi-Lab License 1.0: non-commercial).

`data/MIRAGE_BENCH/{DIG,SIG}/{generate,polish,rewrite}.json`: records {original (human), rewritten (LLM output),
model (17 LLMs), dataset (10 corpora), domain, prompt, system, cot, word counts}. DIG = disjoint inputs (each human
text used once per task), SIG = shared inputs (1,000 human texts per task, re-used by all 17 models).
- original -> label 0, yielded once per distinct text (doc_id "orig:<md5[:16]>", subset = first file it occurs in);
- generate -> label 1 ("Write an article about 150 words ... starting exactly with: <first ~24 words of the human
  text>"; meta human_prefix_words / starts_with_prefix);
- polish -> label -1, variant "polished"; rewrite ("Paraphrase the following text ... without missing any original
  details") -> label -1, variant "rewritten" (human text reworded by an LLM; MIRAGE itself counts both as AI).
group = md5 of the human original. AI doc_id "<DIG|SIG>/<task>:<index in file>".
`data/grok3_polish_zh_{bench,train}.json`: THUCNews (Chinese) news polished by Grok-3 (from the file name), same
record layout without `model` -> lang "zh", originals 0, polished -1.
`data/ai_detection_500_polish.raw_data.json` (DDL's training file) is a byte-identical copy of ImBD's
`data/ai_detection_500_polish.raw_data.json` (source ImBD) and is not yielded here.
Exact repeats of an already-yielded text are skipped (meta["also_in"] on the first).
"""
import hashlib
import os
import re

from corpus.loaders._util import doc, read_json

SOURCE = "frontier/fjc2005_detectanyllm"
CORPUS_SOURCE = "frontier"
FAMILY = "frontier:fjc2005"

TASKS = {"generate": (1, "plain"), "polish": (-1, "polished"), "rewrite": (-1, "rewritten")}
DOMAIN = {"amazon_review_polarity": "review", "openwebtext": "web", "enron_emails": "email", "arxiv": "abstract",
          "big_patent": "other", "xlsum": "news", "xsum": "news", "cnn_dailymail": "news",
          "pubmed_title_abstracts_2019_baseline": "abstract", "nips": "academic", "THUCNews": "news"}
PREFIX = re.compile(r"starting exactly with:\s*(.*)$", re.S)


def _md5(t):
    return hashlib.md5(t.encode()).hexdigest()


def _records(path):
    data = os.path.join(path, "data")
    for setting in ("DIG", "SIG"):
        for task in TASKS:
            yield f"{setting}/{task}", task, "en", read_json(os.path.join(data, "MIRAGE_BENCH", setting, task + ".json"))
    for part in ("bench", "train"):
        yield f"grok3_polish_zh_{part}", "polish", "zh", read_json(os.path.join(data, f"grok3_polish_zh_{part}.json"))


def load(path):
    seen = {}
    for subset, task, lang, recs in _records(path):
        label, variant = TASKS[task]
        orig_subset = subset.split("/")[0] + "/original" if "/" in subset else subset + "/original"
        for i, r in enumerate(recs):
            orig, out = r["original"], r["rewritten"]
            group = _md5(orig)
            domain = DOMAIN[r["dataset"]]
            if orig not in seen:
                seen[orig] = None
                yield doc(f"orig:{group[:16]}" if lang == "en" else f"zh-orig:{group[:16]}", orig, 0, "human",
                          domain, subset=orig_subset, group=group, lang=lang, dataset=r["dataset"],
                          mirage_domain=r["domain"], words=r.get("words_count_original"))
            if out in seen:
                continue
            seen[out] = None
            meta = dict(dataset=r["dataset"], mirage_domain=r["domain"], mirage_task=task,
                        attribute=r.get("attribute"), prompt=r.get("prompt"), has_cot=bool(r.get("cot")),
                        words=r.get("words_count_rewritten"))
            if task == "generate":
                m = PREFIX.search(r.get("prompt") or "")
                if m:
                    pre = m.group(1).strip()
                    meta.update(human_prefix_words=len(pre.split()), starts_with_prefix=out.lstrip().startswith(pre[:30]))
            yield doc(f"{subset}:{i:05d}", out, label, r.get("model") or "grok3", domain, subset=subset, group=group,
                      variant=variant, lang=lang, **meta)

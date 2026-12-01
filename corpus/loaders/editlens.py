"""Pangram's EditLens release (pangramlabs/EditLens at 05a588f, `data/*.csv`, CC BY-NC-SA 4.0).

The repo holds the val and test splits only (the train split is on HF, `pangram/editlens_iclr`):
- `val.csv`, `test.csv`, `test_enron.csv`, `test_llama.csv`: text_type human_written (0), ai_generated (1) and
  ai_edited (-1, variant "edited"; edit magnitude = `cosine_score` and `soft_ngrams_score` in meta). group = md5 of
  `source_text` (the human text an edited or generated row was made from / matched to; md5(text) is the text_id).
- `raid_10k.csv`: 10,000 RAID texts (gpt4, chatgpt, mistral-chat, llama-chat, human); AI rows grouped by prompt.
- `human_detectors.csv`: Russell et al.'s 300 articles (also the held-out set `humdet`, jenna-russell/human_detectors);
  `model` of a human row names the experiment it was paired in; grouped by title.
- `nonnative_english.csv`: Liang et al.'s 91 TOEFL essays (row i = TOEFL_real_91 item i = SlopBench essay-toefl-000i;
  rows 45 and 50 are the same essay, kept as in Liang's list).
Every file carries detector scores (Pangram v3.2, Binoculars, Fast-DetectGPT, EditLens RoBERTa/Llama) -> meta["detectors"].
Exact repeats of a text already yielded (test_llama repeats test.csv's human texts; a few rows repeat within a file,
including ai_edited rows whose text equals the human source unchanged) are skipped, except in nonnative_english.
"""
import hashlib
import json
import os

from corpus.loaders._util import doc, read_csv

SOURCE = "frontier/pangramlabs_EditLens"
CORPUS_SOURCE = "frontier"
FAMILY = "frontier:pangramlabs"

EDITLENS = ("val", "test", "test_enron", "test_llama")
TYPE = {"human_written": (0, "plain"), "ai_generated": (1, "plain"), "ai_edited": (-1, "edited")}
DOMAIN = {"news": "news", "reddit_writing_prompts": "story", "fineweb_edu": "web", "amazon_reviews": "review",
          "google_reviews": "review", "enron_email": "email"}
RAID_DOMAIN = {"reddit": "social", "wiki": "wiki", "news": "news", "poetry": "poetry", "books": "wiki",
               "recipes": "other", "abstracts": "abstract", "reviews": "review"}
SCORES = ("pangram_v3.2", "binoculars", "fastdetectgpt", "editlens_roberta-large", "editlens_Llama-3.2-3B")


def _num(v):
    if v is None or v == "":
        return None
    try:
        return int(v) if v.lstrip("-").isdigit() else float(v)
    except ValueError:
        return v


def _detectors(r):
    out = {}
    for s in SCORES:
        if f"{s}_score" in r:
            out[s] = _num(r[f"{s}_score"])
        if f"{s}_bucket" in r:
            out[f"{s}_bucket"] = _num(r[f"{s}_bucket"])
    return out


def _md5(t):
    return hashlib.md5(t.encode()).hexdigest()


def _rows(path):
    data = os.path.join(path, "data")
    for subset in EDITLENS:
        for r in read_csv(os.path.join(data, subset + ".csv")):
            label, variant = TYPE[r["text_type"]]
            if str(label) != r["label"]:
                raise ValueError(f"{subset} {r['text_id']}: text_type {r['text_type']} but label {r['label']}")
            meta = dict(text_id=r["text_id"], source_id=r["source_id"], el_source=r["source"], split=r["split"],
                        text_type=r["text_type"], detectors=_detectors(r))
            if label != 0:
                meta.update(cosine_score=_num(r["cosine_score"]), soft_ngrams_score=_num(r["soft_ngrams_score"]))
            yield (f"{subset}:{r['text_id']}", r["text"], label, r["model"], DOMAIN[r["source"]], subset,
                   "src:" + _md5(r["source_text"]), variant, meta)
    for i, r in enumerate(read_csv(os.path.join(data, "raid_10k.csv"))):
        label = int(r["label"])
        meta = dict(raid_domain=r["domain"], prompt=r["prompt"], detectors=_detectors(r))
        group = "raid:" + _md5(r["domain"] + "\n" + r["prompt"]) if r["prompt"] else None
        yield (f"raid_10k:{i:05d}", r["text"], label, r["model"], RAID_DOMAIN[r["domain"]], "raid_10k", group,
               "plain", meta)
    for i, r in enumerate(read_csv(os.path.join(data, "human_detectors.csv"))):
        label = int(r["label"])
        exp = r["model"]
        meta = dict(title=r["title"], outlet=r["source"], experiment=exp, detectors=_detectors(r),
                    annotators=[{"guess": c.get("guess"), "confidence": c.get("confidence")}
                                for c in json.loads(r["comments"] or "[]")])
        gen, variant = "human", "plain"
        if label == 1:
            gen = exp
            for v in ("paraphrased", "humanized"):
                if exp.startswith(v + "_"):
                    gen, variant = exp[len(v) + 1:], v
                    meta["tool"] = "not recorded in the file"
        yield (f"human_detectors:{i:03d}", r["text"], label, gen, "news", "human_detectors", "title:" + r["title"],
               variant, meta)


def load(path):
    seen = {}
    for doc_id, text, label, gen, domain, subset, group, variant, meta in _rows(path):
        first = seen.get(text)
        if first is not None:
            first["meta"].setdefault("also_in", []).append(f"{doc_id} ({meta.get('text_type', label)})")
            continue
        d = doc(doc_id, text, label, gen, domain, subset=subset, group=group, variant=variant, **meta)
        seen[text] = d
    yield from seen.values()
    first_of = {}
    for i, r in enumerate(read_csv(os.path.join(path, "data", "nonnative_english.csv"))):
        g = first_of.setdefault(r["text"], i)
        yield doc(f"nonnative_english:{i:03d}", r["text"], int(r["label"]), "human", "essay",
                  subset="nonnative_english", group=f"nonnative_english:{g:03d}", liang_index=i,
                  slop_id=f"essay-toefl-{i:04d}", detectors=_detectors(r))

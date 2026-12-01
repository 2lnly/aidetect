"""Lastde detector (Xu et al., training-free detection via local/global time-series features; repo Lastde_Detector).

DetectGPT-format data ({"original": [...], "sampled": [...]}: "original" = human text truncated to the length of
its sample, "sampled" = continuation by the source model of the first 30 tokens of the same human text):
  datasets/human_llm_data_for_experiment/<dataset>_<model>.raw_data.json  xsum/squad/writing/reddit x 15 models
  datasets/decoding_strategies_data/xsum_gpt2_xl_{Temperature,Topk,Topp}  (decoding kept in meta)
  datasets/multi_language_data/economy_chinese_qwen1.5_7b (zh), wmt16_english_mgpt (Europarl; mGPT often ignores
      the prefix and drifts into other languages: samples with few English function words get lang "und")
  datasets/paraphrasing_attack_data/xsum_gpt4turbo_paws_paraphrasing_attack: "sampled" paraphrased sentence by
      sentence with T5_Paraphrase_Paws -> label 1 variant "paraphrased"; its "original"s are the unmodified humans.
  experiment_results/paraphrasing_attack_results/{reddit,writing}_gpt4turbo_paws_..._black.lastde_doubleplus.json:
      detector outputs whose raw_results carry the only copy of the reddit/writing paraphrased samples (their
      originals duplicate human_llm_data_for_experiment and are not re-yielded).
  datasets/human_original_data/*.json: 150 untruncated human source documents per dataset (label 0).
original -> 0; sampled -> 1 plain with meta continuation_of_prefix. The originals of each file are a different
random draw from the source dataset (and truncated per pair), so group = "<dataset>:<hash of first 30 words>"
(first 60 characters for Chinese) to tie a human text, its truncations and its samples together.

Mislabelled files: squad_gemma_7b and writing_gemma_7b actually contain XSum news (they share originals with the
xsum files): subset keeps the file name, domain is "news" and meta content_dataset="xsum".

Skipped: perturbation_data_detectgpt_npr, regeneration_data_dnagpt, sample_numbers_compare_dataset_detectgpt_npr_dnagpt
(original/sampled identical to xsum_llama3_8b / xsum_gemma_7b, plus T5 perturbations and DNA-GPT regenerations
which are detector internals), response_lengths_data (windows cut out of xsum_gpt4turbo texts already yielded),
*.args.json, all other experiment_results (detector scores over the same texts).
"""
import hashlib
import os

from ._util import doc, read_json

SOURCE = "Lastde_Detector"

DOMAIN = {"xsum": "news", "squad": "wiki", "writing": "story", "reddit": "qa", "economy": "qa", "wmt16": "speech"}
LANG = {"economy": "zh"}
FOLDERS = ["human_llm_data_for_experiment", "decoding_strategies_data", "multi_language_data",
           "paraphrasing_attack_data"]
MISLABELLED = {"squad_gemma_7b": "xsum", "writing_gemma_7b": "xsum"}
EN_FUNC = {"the", "and", "of", "to", "a", "in", "is", "that", "it", "for", "i", "we", "this", "on", "be", "are"}


def _group(ds, text):
    key = "".join(text.split())[:60] if LANG.get(ds) == "zh" else " ".join(text.split()[:30])
    return f"{ds}:{hashlib.sha1(key.encode()).hexdigest()[:12]}"


def _lang(ds, text, sampled):
    if LANG.get(ds):
        return LANG[ds]
    if ds == "wmt16" and sampled:
        w = text.lower().split()
        if not w or sum(x in EN_FUNC for x in w) / len(w) < 0.08:
            return "und"
    return "en"


def _process_spaces(s):
    for a, b in [(" ,", ","), (" .", "."), (" ?", "?"), (" !", "!"), (" ;", ";"), (" '", "'"), (" ’ ", "'"),
                 (" :", ":"), ("<newline>", "\n"), ("`` ", '"'), (" ''", '"'), ("''", '"'), (".. ", "... "),
                 (" )", ")"), ("( ", "("), (" n't", "n't"), (" i ", " I "), (" i'", " I'"), ("\\'", "'"),
                 ("\n ", "\n")]:
        s = s.replace(a, b)
    return s.strip()


def _human_original(path):
    base = os.path.join(path, "datasets", "human_original_data")
    for f in sorted(os.listdir(base)):
        if not f.endswith(".json"):
            continue
        name = f[:-5]
        d = read_json(os.path.join(base, f))
        ds = name.split("_")[0]
        keys = sorted(next(iter(d.values())).keys(), key=int)
        for k in keys:
            if name == "xsum":
                text, meta = d["document"][k], {"summary": d["summary"][k]}
            elif name == "squad":
                text, meta = d["context"][k], {}
            elif name == "writing":
                p = d["prompts"][k].replace("[ WP ]", "").replace("[ OT ]", "")
                text, meta = _process_spaces(p + " " + d["stories"][k].replace("[ WP ]", "").replace("[ OT ]", "")), {}
            elif name == "reddit":
                text, meta = d["Question"][k] + " " + d["Answer"][k], {}
            elif name == "economy_chinese":
                text, meta = d["Question"][k] + " " + d["Text"][k], {}
            else:
                text, meta = d["text"][k], {}
            if not text or not text.strip():
                continue
            yield doc(f"datasets/human_original_data/{f}:{k}", text, 0, "human", DOMAIN[ds],
                      subset=f"human_original_data/{name}", group=_group(ds, text), lang=LANG.get(ds, "en"),
                      orig_id=d["id"][k] if "id" in d else None, **meta)


def _pairs(rel, originals, sampled, ds, model, subset, extra, variant="plain", yield_originals=True):
    content = MISLABELLED.get(subset, ds)
    domain = DOMAIN[content]
    meta = dict(extra)
    if content != ds:
        meta["content_dataset"] = content
    for i, (o, s) in enumerate(zip(originals, sampled)):
        g = _group(content, o)
        if yield_originals and o.strip():
            yield doc(f"{rel}:{i}:original", o, 0, "human", domain, subset=subset, group=g,
                      lang=_lang(ds, o, False), **meta)
        if s.strip() and s != o:
            yield doc(f"{rel}:{i}:sampled", s, 1, model, domain, subset=subset, group=g, variant=variant,
                      lang=_lang(ds, s, True), continuation_of_prefix=True, **meta)


def load(path):
    yield from _human_original(path)
    for folder in FOLDERS:
        fdir = os.path.join(path, "datasets", folder)
        for f in sorted(os.listdir(fdir)):
            if not f.endswith(".raw_data.json"):
                continue
            stem = f[: -len(".raw_data.json")]
            rel = f"datasets/{folder}/{f}"
            d = read_json(os.path.join(fdir, f))
            ds = stem.split("_")[0]
            extra, variant = {"folder": folder}, "plain"
            if folder == "decoding_strategies_data":
                model, extra["decoding"] = stem[len("xsum_"):].rsplit("_", 1)
            elif folder == "multi_language_data":
                model = stem.split("_", 2)[2]
            elif folder == "paraphrasing_attack_data":
                model = stem.split("_")[1]
                extra["paraphraser"], variant = "t5_paraphrase_paws", "paraphrased"
            else:
                model = stem.split("_", 1)[1]
            yield from _pairs(rel, d["original"], d["sampled"], ds, model, stem, extra, variant)
    rdir = os.path.join(path, "experiment_results", "paraphrasing_attack_results")
    for f in sorted(os.listdir(rdir)):
        ds = f.split("_")[0]
        if ds == "xsum" or not f.endswith(".json"):
            continue  # the xsum attack texts are in datasets/paraphrasing_attack_data
        rows = read_json(os.path.join(rdir, f))["raw_results"]
        stem = f.split("_black")[0]
        yield from _pairs(f"experiment_results/paraphrasing_attack_results/{f}", [r["original"] for r in rows],
                          [r["sampled"] for r in rows], ds, stem.split("_")[1], stem,
                          {"folder": "paraphrasing_attack_results", "paraphraser": "t5_paraphrase_paws"},
                          "paraphrased", yield_originals=False)

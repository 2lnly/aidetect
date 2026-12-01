"""AdaDetectGPT (Zhou et al., 2025): https://github.com/Mamba413/AdaDetectGPT.

Only data released in the repo: exp_gpt3to4/data/{dataset}_{model}.raw_data.json in the Fast-DetectGPT format
{"original": [...human...], "sampled": [...model...]} (150 pairs per file, index-aligned across files of one
dataset), with an .args.json beside each. Datasets: xsum (news), writing (WritingPrompts stories), pubmed
(PubMedQA "Question: ... Answer: ..."), essay, yelp. Models: gpt-3.5-turbo, gpt-4, gpt-4o, gemini-2.5-flash,
claude-3-5-haiku.

The sampled texts are chat-model continuations of a human prefix, trimmed to the length of the original
(scripts/data_builder.py). The old runs (gpt-3.5-turbo/gpt-4 args without "n_prompts") used the usual 30-token
prefix (~23 words, ~13% of the text): label 1, variant "plain", meta continuation_of_prefix. The newer runs
(args "n_prompts": 120) prefixed 120 tokens of human text, so ~40-65% of each sampled text is the human
original (Claude often re-typed it after a "Here's an essay" preamble): these are scored per document by the share
of words copied from the original (difflib blocks of >= 5 words); share >= 0.25 -> label -1 (variant
"continued"), else label 1. pubmed: the human part is the question, the answer is the model's -> label 1.
group = f"{dataset}:{index}". The same human originals recur in every file of a dataset (yielded each time with
distinct doc_ids; the builder deduplicates by text).
"""
import difflib
import json
import os

from corpus.loaders._util import doc, files

SOURCE = "AdaDetectGPT"

DOMAIN = {"xsum": "news", "writing": "story", "pubmed": "medical", "essay": "essay", "yelp": "review",
          "squad": "wiki"}


def _human_share(orig, samp):
    a, b = orig.split(), samp.split()
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    cov = sum(m.size for m in sm.get_matching_blocks() if m.size >= 5)
    return cov / max(1, len(b))


def load(path):
    for fp in files(os.path.join(path, "exp_gpt3to4", "data"), [".raw_data.json"]):
        rel = os.path.relpath(fp, path)
        name = os.path.basename(fp)[: -len(".raw_data.json")]
        dataset, model = name.split("_", 1)
        args = {}
        ap = fp[: -len(".raw_data.json")] + ".args.json"
        if os.path.exists(ap):
            with open(ap, encoding="utf-8") as fh:
                args = json.load(fh)
        n_prompts = args.get("n_prompts", 30)
        with open(fp, encoding="utf-8") as fh:
            d = json.load(fh)
        domain = DOMAIN.get(dataset, "other")
        for i, t in enumerate(d["original"]):
            if t and t.strip():
                yield doc(f"{rel}:original:{i}", t, 0, "human", domain, subset=dataset, group=f"{dataset}:{i}",
                          index=i)
        for i, (o, t) in enumerate(zip(d["original"], d["sampled"])):
            if not t or not t.strip():
                continue
            share = round(_human_share(o, t), 3)
            meta = {"index": i, "continuation_of_prefix": True, "prefix_tokens": n_prompts,
                    "human_prefix_share": share}
            if dataset != "pubmed" and n_prompts > 30 and share >= 0.25:
                yield doc(f"{rel}:sampled:{i}", t, -1, model, domain, subset=dataset, group=f"{dataset}:{i}",
                          variant="continued", **meta)
            else:
                yield doc(f"{rel}:sampled:{i}", t, 1, model, domain, subset=dataset, group=f"{dataset}:{i}",
                          **meta)

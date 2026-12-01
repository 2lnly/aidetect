"""Fast-DetectGPT (Bao et al., ICLR 2024; repo fast-detect-gpt).

Released data = DetectGPT-format files {"original": [...], "sampled": [...]}:
  exp_main/data/<dataset>_<model>.raw_data.json     squad/writing/xsum x gpt2-xl, opt-2.7b, gpt-neo-2.7B, gpt-j-6B,
                                                    gpt-neox-20b (300 pairs for squad, 500 otherwise)
  exp_gpt3to4/data/<dataset>_<model>.raw_data.json  pubmed/writing/xsum x davinci, gpt-3.5-turbo, gpt-4 (150 pairs)
"original" = human text (XSum news, SQuAD contexts, WritingPrompts prompt+story, PubMedQA "Question: .. Answer: ..")
truncated to the word length of its sample -> label 0. "sampled" = the source model's continuation of the first 30
tokens of the same human text (the prefix is included in the text; for chat models the prompt asked for a ~150-word
article starting with the prefix, for pubmed a ~50-word answer to the question) -> label 1, variant "plain",
meta continuation_of_prefix=True and shared_prefix_words (leading words identical to the paired original).
Decoding settings come from the matching *.args.json.

Each file draws its own random sample of source documents (and truncates each per pair), so the same human text
recurs at different indices and lengths: group = "<dataset>:<sha1 of the original's first 30 words>" ties a human
text, its truncations and its samples together (same key as the other DetectGPT-format loaders).

Skipped: exp_*/results/*.json are detector outputs whose raw_results repeat exactly the original/sampled texts of the
data files (verified for all 357 non-perturbation result files) plus scores; *.perturbation_100.json additionally
hold T5 mask-filling perturbations ("perturbed_*"), which are detector internals, not documents.
"""
import hashlib
import os

from ._util import doc, read_json

SOURCE = "fast-detect-gpt"

DOMAIN = {"xsum": "news", "squad": "wiki", "writing": "story", "pubmed": "medical"}
EXPERIMENTS = ["exp_main", "exp_gpt3to4"]


def group_key(ds, text, lang="en"):
    words = text.split()
    key = "".join(words)[:60] if lang == "zh" else " ".join(words[:30])
    return f"{ds}:{hashlib.sha1(key.encode()).hexdigest()[:12]}"


def shared_prefix_words(a, b):
    a, b = a.split(), b.split()
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


def decoding(args):
    if not args:
        return None
    if args.get("do_top_p"):
        return f"top_p={args.get('top_p')}"
    if args.get("do_top_k"):
        return f"top_k={args.get('top_k')}"
    if args.get("do_temperature"):
        return f"temperature={args.get('temperature')}"
    return "sampling"


def detectgpt_docs(root, rel, ds, model, subset, domain=None, lang="en", continuation=True, generator=None,
                   group_ds=None, **meta):
    """Docs of one DetectGPT-format raw_data.json (root/rel): originals -> 0, samples -> 1 plain."""
    d = read_json(os.path.join(root, rel))
    orig, samp = d["original"], d["sampled"]
    if len(orig) != len(samp):
        raise ValueError(f"{rel}: {len(orig)} originals vs {len(samp)} samples")
    domain = domain or DOMAIN[ds]
    for i, (o, s) in enumerate(zip(orig, samp)):
        g = group_key(group_ds or ds, o, lang)
        if o.strip():
            yield doc(f"{rel}:{i}:original", o, 0, "human", domain, subset=subset, group=g, lang=lang, dataset=ds,
                      **meta)
        if s.strip():
            yield doc(f"{rel}:{i}:sampled", s, 1, generator or model, domain, subset=subset, group=g, lang=lang,
                      dataset=ds, continuation_of_prefix=continuation, shared_prefix_words=shared_prefix_words(o, s),
                      **meta)


def load(path):
    for exp in EXPERIMENTS:
        ddir = os.path.join(path, exp, "data")
        for f in sorted(os.listdir(ddir)):
            if not f.endswith(".raw_data.json"):
                continue
            name = f[: -len(".raw_data.json")]
            ds, model = name.split("_", 1)
            args_f = os.path.join(ddir, name + ".args.json")
            args = read_json(args_f) if os.path.exists(args_f) else {}
            yield from detectgpt_docs(path, f"{exp}/data/{f}", ds, model, f"{exp}/{name}", experiment=exp,
                                      decoding=decoding(args))

"""ReMoDetect (Lee et al., NeurIPS 2024, reward-model-based LLM text detection; github.com/hyunseoklee-ai/ReMoDetect).

exp/data/<dataset>_<model>.raw_data.json: Fast-DetectGPT format {"original": [...], "sampled": [...]} for
xsum / writing / pubmed x claude, gpt-3.5-turbo, gpt-4, gpt4turbo, llama (150 pairs each; 147/149 for gpt4turbo
xsum/writing). "original" -> 0; "sampled" -> 1 plain with meta continuation_of_prefix (the model continues the
first 30 tokens of the human text; pubmed samples are the human question + "Answer:" + the model's answer).
Model ids per scripts/data_builder.py: claude = claude-3-opus-20240229, gpt4turbo = gpt-4-turbo-0409,
llama = llama3-70b-8192 (meta model_id). The same 150 human texts are reused across models (truncated per pair),
so group = "<dataset>:<index of the first file/row with the same first 30 words>".
Skipped: *.args.json (generation settings).
"""
import os

from ._util import doc, read_json

SOURCE = "ReMoDetect"

DOMAIN = {"xsum": "news", "writing": "story", "pubmed": "medical"}
MODEL_ID = {"claude": "claude-3-opus-20240229", "gpt4turbo": "gpt-4-turbo-0409", "llama": "llama3-70b-8192",
            "gpt-3.5-turbo": "gpt-3.5-turbo", "gpt-4": "gpt-4"}


def load(path):
    ddir = os.path.join(path, "exp", "data")
    groups = {}
    for f in sorted(os.listdir(ddir)):
        if not f.endswith(".raw_data.json"):
            continue
        stem = f[: -len(".raw_data.json")]
        ds, model = stem.split("_", 1)
        d = read_json(os.path.join(ddir, f))
        for i, (o, s) in enumerate(zip(d["original"], d["sampled"])):
            g = groups.setdefault((ds, " ".join(o.split()[:30])), f"{ds}:{i}")
            if o.strip():
                yield doc(f"exp/data/{f}:{i}:original", o, 0, "human", DOMAIN[ds], subset=stem, group=g)
            if s.strip() and s != o:
                yield doc(f"exp/data/{f}:{i}:sampled", s, 1, model, DOMAIN[ds], subset=stem, group=g,
                          continuation_of_prefix=True, model_id=MODEL_ID.get(model, model))

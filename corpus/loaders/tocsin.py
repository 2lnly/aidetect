"""TOCSIN (Ma & Wang, EMNLP 2024, "Zero-Shot Detection of LLM-Generated Text using Token Cohesiveness").

The repo borrows its data from Fast-DetectGPT (DetectGPT format {"original": [...], "sampled": [...]}):
  exp_Open_source_model/data/<dataset>_<model>.raw_data.json  squad/writing/xsum x gpt2-xl, opt-2.7b, gpt-neo-2.7B,
      gpt-j-6B, gpt-neox-20b: byte-identical to fast-detect-gpt exp_main/data
  exp_API-based_model/data/<dataset>_<model>.raw_data.json    pubmed/writing/xsum x gpt-3.5-turbo, gpt-4 (byte-identical
      to fast-detect-gpt exp_gpt3to4/data) and "gemini" (new: 150 pubmed, 143 writing, 131 xsum pairs; the Gemini
      version and generation script are not in the repo, generator kept as "gemini").
"original" -> label 0 (human text truncated to its sample's length); "sampled" -> label 1 "plain", the source model's
continuation of the first 30 tokens of the same human text (meta continuation_of_prefix, shared_prefix_words).
group = "<dataset>:<sha1 of the original's first 30 words>" (as in the fastdetectgpt loader), since the same human
text recurs at different indices and truncations across files.

Skipped: API_based_results/ and Open_source_results/ (detector scores only, no texts), the placeholder files "123".
"""
import os

from ._util import read_json
from .fastdetectgpt import decoding, detectgpt_docs

SOURCE = "TOCSIN"

EXPERIMENTS = ["exp_Open_source_model", "exp_API-based_model"]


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

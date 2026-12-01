"""Glimpse (Bao et al., ICLR 2025; built on Fast-DetectGPT). DetectGPT-format data {"original": [...], "sampled": [...]}:

  exp_main/data/<dataset>_<model>.raw_data.json  pubmed/writing/xsum x gpt-3.5-turbo, gpt-4 (byte-identical to
      fast-detect-gpt exp_gpt3to4/data), claude-3-opus-20240229, claude-3-sonnet-20240229, gemini-1.5-pro (150 pairs
      each; chat prompt "write an article with about 150 words starting exactly with: <first 30 tokens>", pubmed:
      "answer the question in about 50 words", temperature 0.8).
      "original" -> label 0 (human text truncated to its sample's length); "sampled" -> label 1 "plain", meta
      continuation_of_prefix=True, shared_prefix_words = leading words identical to the original (median ~21).
      group = "<dataset>:<sha1 of the original's first 30 words>" (same key as the fastdetectgpt loader).
  exp_langs/data/<language>_chatgpt.raw_data.json  150 human/ChatGPT pairs per language sampled from M4
      (scripts/make_data_m4.py: original = M4 human_text, sampled = M4 machine_text of the same item; not prefix
      continuations). Non-English: lang = ar/bg/zh/id/ru/ur. The M4 pairing is topical for ru/ur/id/bg but barely
      visible for zh (qazh) and ar; group = "m4-<language>:<hash of the human text>" shared by the pair anyway.

Skipped: exp_*/results/*.json (detector outputs: raw_results repeat the data texts with scores), exp_main/model/*.pt
(MLP weights), assets.
"""
import os

from ._util import read_json
from .fastdetectgpt import decoding, detectgpt_docs

SOURCE = "glimpse"

LANGS = {"arabic": ("ar", "wiki", "arabic_chatGPT.jsonl"), "bulgarian": ("bg", "news",
         "bulgarian_true_and_fake_news_chatGPT.jsonl"), "chinese": ("zh", "qa", "qazh_chatgpt.jsonl"),
         "indonesian": ("id", "news", "id-newspaper_chatGPT.jsonl"), "russian": ("ru", "other", "russian_chatGPT.jsonl"),
         "urdu": ("ur", "news", "urdu_chatGPT.jsonl")}


def load(path):
    ddir = os.path.join(path, "exp_main", "data")
    for f in sorted(os.listdir(ddir)):
        if not f.endswith(".raw_data.json"):
            continue
        name = f[: -len(".raw_data.json")]
        ds, model = name.split("_", 1)
        args_f = os.path.join(ddir, name + ".args.json")
        args = read_json(args_f) if os.path.exists(args_f) else {}
        yield from detectgpt_docs(path, f"exp_main/data/{f}", ds, model, f"exp_main/{name}", experiment="exp_main",
                                  decoding=decoding(args))
    ldir = os.path.join(path, "exp_langs", "data")
    for f in sorted(os.listdir(ldir)):
        if not f.endswith(".raw_data.json"):
            continue
        name = f[: -len(".raw_data.json")]
        language, model = name.split("_", 1)
        lang, domain, m4_file = LANGS[language]
        yield from detectgpt_docs(path, f"exp_langs/data/{f}", language, model, f"exp_langs/{name}", domain=domain,
                                  lang=lang, continuation=False, group_ds=f"m4-{language}", experiment="exp_langs",
                                  m4_file=m4_file)

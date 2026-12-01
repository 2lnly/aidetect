"""DAIGT v2 (Kaggle "LLM - Detect AI Generated Text" training data), GitHub copy toshan07/LLM-AI-Generated-Text-Detection.

Files: train_v2_drcat_02.csv (text, label, prompt_name, source, RDizzl3_seven) and the competition's train_essays.csv
(id, prompt_id, text, generated). Every train_essays.csv essay is also a v2 row (source "train_essays"); the competition
id and prompt_id are attached to those rows, and only train_essays rows missing from v2 are yielded separately.
test_essays.csv (3 dummy rows), sample_submission.csv and train_prompts.csv (prompts and source articles) are not
documents. Human rows are PERSUADE 2.0 essays (source "persuade_corpus") and the competition's student essays
(source "train_essays"). group is None: the builder splits DAIGT by a text hash.
"""
import os

from ._util import doc, read_csv

SOURCE = "LLM-AI-Generated-Text-Detection"

# v2 `source` value -> model name. The raw value is kept in meta["source"]. Names say the model family only where the
# source name does; "v1"/"v2"/"v6"/"v7" suffixes are DAIGT batch versions, not model versions.
GENERATORS = {
    "mistral7binstruct_v1": "mistral-7b-instruct",
    "mistral7binstruct_v2": "mistral-7b-instruct",
    "mistralai/Mistral-7B-Instruct-v0.1": "mistral-7b-instruct-v0.1",
    "llama2_chat": "llama-2-chat",
    "NousResearch/Llama-2-7b-chat-hf": "llama-2-7b-chat",
    "llama_70b_v1": "llama-70b",
    "falcon_180b_v1": "falcon-180b",
    "chat_gpt_moth": "chatgpt",
    "radek_500": "gpt-3.5-turbo",  # Radek Osmulski's 500 gpt-3.5-turbo essays (not stated in this repo)
    "radekgpt4": "gpt-4",
    "darragh_claude_v6": "claude",
    "darragh_claude_v7": "claude",
    "kingki19_palm": "palm",
    "palm-text-bison1": "text-bison-001",
    "cohere-command": "cohere-command",
    "train_essays": "unknown",  # the competition's 3 example generated essays
}


def _generator(source):
    return GENERATORS.get(source, source.lower())


def load(path):
    comp = {}
    for r in read_csv(os.path.join(path, "train_essays.csv")):
        comp.setdefault(r["text"], r)
    seen = set()
    for i, r in enumerate(read_csv(os.path.join(path, "train_v2_drcat_02.csv"))):
        label = int(r["label"])
        src = r["source"]
        meta = {"source": src, "prompt_name": r["prompt_name"], "RDizzl3_seven": r["RDizzl3_seven"] == "True"}
        c = comp.get(r["text"])
        if c is not None:
            seen.add(r["text"])
            meta.update(essay_id=c["id"], prompt_id=c["prompt_id"])
        yield doc(f"v2:{i}", r["text"], label, "human" if label == 0 else _generator(src), "essay",
                  subset="train_v2_drcat_02", **meta)
    for i, r in enumerate(read_csv(os.path.join(path, "train_essays.csv"))):
        if r["text"] in seen:
            continue
        label = int(r["generated"])
        yield doc(f"train_essays:{r['id']}", r["text"], label, "human" if label == 0 else "unknown", "essay",
                  subset="train_essays", source="train_essays", essay_id=r["id"], prompt_id=r["prompt_id"])

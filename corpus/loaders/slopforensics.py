"""Slop Forensics (github.com/sam-paech/slop-forensics): model outputs under `results_by_domain/<domain>/datasets/
generated_<org>__<model>.jsonl` (rows: source, id, prompt, model, output).

- essays: 10 models answering ChristophSchuhmann/essays-with-instructions prompts ("write the essay that produced this
  summary"), up to 2,000 per model; domain "essay".
- varied_prompts: 9 models answering akoksal/LongForm instructions (web/Wikipedia/StackExchange/WikiHow-style
  requests); domain "web". Its generated_z-ai__glm-4.6.jsonl is a byte-identical copy of the essays file (source
  field = essays-with-instructions), so it is skipped.
group = "<prompt dataset>:<id>" (the same id carries the same prompt for every model). The prompt text is not kept.
`results_by_domain/creative_writing/` and `human_writing/` hold only n-gram/slop profiles (no texts); analysis/,
slop_lists/ and slop_profile_results.json are statistics. There is no `results/datasets/` folder in the repository
(the README's default output path), so no other model text exists here. Licence: MIT (LICENSE, Sam Paech 2025).
"""
import hashlib
import os
import re

from corpus.loaders._util import doc, files, read_jsonl

SOURCE = "frontier/sam-paech_slop-forensics"
CORPUS_SOURCE = "frontier"
FAMILY = "frontier:sam-paech"

DOMAINS = ["essays", "varied_prompts"]
PROMPT_DOMAIN = {"ChristophSchuhmann/essays-with-instructions": "essay", "akoksal/LongForm": "web"}
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_WORD = re.compile(r"\w")


def _lang(text):
    return "zh" if len(_CJK.findall(text)) > 0.3 * max(1, len(_WORD.findall(text))) else "en"


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    seen_files = set()
    for dom in DOMAINS:
        for f in files(os.path.join(path, "results_by_domain", dom, "datasets"), [".jsonl"]):
            digest = _sha(f)
            if digest in seen_files:  # byte-identical copy of a file already read
                continue
            seen_files.add(digest)
            fname = os.path.basename(f)
            for r in read_jsonl(f):
                text = r.get("output") or ""
                if not text.strip():
                    continue
                src = r["source"]
                raw = r["model"]
                yield doc(f"{dom}/{fname[:-6]}/{r['id']}", text, 1, raw.split("/", 1)[-1], PROMPT_DOMAIN[src],
                          subset=f"{dom}/{fname[:-6]}", group=f"{src.split('/')[-1]}:{r['id']}", lang=_lang(text),
                          model_raw=raw, prompt_source=src, prompt_id=r["id"])

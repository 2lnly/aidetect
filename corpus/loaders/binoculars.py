"""Binoculars (Hans et al., 2024): https://github.com/ahans30/Binoculars.

datasets/core/{cc_news,cnn,pubmed}/{name}-{falcon7,llama2_13}.jsonl: one row per human document (cc_news "text",
cnn "article", pubmed "article") with "<model>_generated_text_wo_prompt": the model's continuation of a prompt
taken from the start of the human document, with the prompt removed (so the AI text often starts mid-sentence).
Human: label 0; continuation: label 1, variant "plain", meta continuation_of_prefix/prompt_removed. Generators
falcon-7b and llama-2-13b (base models, per the column names).

datasets/robustness/open_orca/{style}-llama2-13b-chat.jsonl: Open-Orca prompts ("question", a FLAN/T0/NIv2 task
prompt - not a document, skipped) with "response" (Open-Orca's own answer, written by GPT-4 or GPT-3.5-turbo: label
1, generator "unknown", yielded once per Open-Orca id) and the Llama-2-13b-chat answer generated under a system
prompt style (default / carl-sagan / pirate / no-robotic-words): label 1, variant "plain" for default,
"prompted_style" otherwise. A few dozen chat outputs are degenerate (mostly non-letters): flagged meta["degenerate"].

group: core f"{dataset}:{sha1(human text)[:16]}" (shared by the human document and its continuation, and across
the falcon/llama files); open_orca f"open_orca:{id}".
"""
import hashlib
import json
import os

from corpus.loaders._util import doc, files, read_jsonl

SOURCE = "Binoculars"

CORE = {"cc_news": ("text", "news"), "cnn": ("article", "news"), "pubmed": ("article", "medical")}
GEN = {"falcon-7b": "falcon-7b", "Llama-2-13b-chat-hf": "llama-2-13b-chat", "Llama-2-13b-hf": "llama-2-13b"}


def _gen_key(row):
    ks = [k for k in row if k.endswith("_generated_text_wo_prompt")]
    return ks[0] if ks else None


def _gen_name(key):
    for k, v in GEN.items():
        if k in key:
            return v
    return key[: -len("_generated_text_wo_prompt")]


def _alpha(t):
    t = t.strip()
    return sum(c.isalpha() or c.isspace() for c in t) / max(1, len(t))


def load(path):
    for fp in files(os.path.join(path, "datasets", "core"), [".jsonl"]):
        rel = os.path.relpath(fp, path)
        dataset = os.path.basename(os.path.dirname(fp))
        hkey, domain = CORE[dataset]
        for i, r in enumerate(read_jsonl(fp)):
            h = r.get(hkey) or ""
            group = f"{dataset}:{hashlib.sha1(h.encode()).hexdigest()[:16]}"
            meta = {("site" if k == "domain" else k): r[k] for k in ("title", "url", "domain", "date", "id") if r.get(k)}
            if h.strip():
                yield doc(f"{rel}:{i}:human", h, 0, "human", domain, subset=dataset, group=group, **meta)
            gk = _gen_key(r)
            g = r.get(gk) if gk else None
            if g and g.strip():
                yield doc(f"{rel}:{i}:generated", g, 1, _gen_name(gk), domain, subset=dataset, group=group,
                          continuation_of_prefix=True, prompt_removed=True, **meta)

    seen = set()
    for fp in files(os.path.join(path, "datasets", "robustness"), [".jsonl"]):
        rel = os.path.relpath(fp, path)
        style = os.path.basename(fp).split("-llama2")[0]
        for i, r in enumerate(read_jsonl(fp)):
            rid = r.get("id") or f"{rel}:{i}"
            group = f"open_orca:{rid}"
            resp = r.get("response") or ""
            if resp.strip() and rid not in seen:
                seen.add(rid)
                yield doc(f"open_orca:{rid}:response", resp, 1, "unknown", "qa", subset="open_orca_response",
                          group=group, generator_note="Open-Orca response (GPT-4 or GPT-3.5-turbo)", orca_id=rid)
            gk = _gen_key(r)
            g = r.get(gk) if gk else None
            if g and g.strip():
                meta = {"orca_id": rid, "system_prompt_style": style}
                if _alpha(g) < 0.7:
                    meta["degenerate"] = True
                yield doc(f"{rel}:{i}:generated", g, 1, _gen_name(gk), "qa", subset=f"open_orca_{style}", group=group,
                          variant="plain" if style == "default" else "prompted_style", **meta)

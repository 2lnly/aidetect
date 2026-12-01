"""CHEAT (Yu et al., 2023): https://github.com/botianzhe/CHEAT - IEEE abstracts written / polished by ChatGPT.

data/ieee-init.jsonl: the original (human) abstracts -> label 0.
data/ieee-chatgpt-generation.jsonl: abstracts ChatGPT wrote from the title and keywords -> label 1.
data/ieee-chatgpt-polish.jsonl: the human abstract polished by ChatGPT -> label -1, variant "polished".
data/ieee-chatgpt-fusion.jsonl: human/ChatGPT hybrids (about half the sentences from the human abstract, half
from the polished one) -> label -1, variant "mixed_spans"; 133 fusion texts are identical to their human abstract
(skipped, they are the human text) and 2 identical to the polished one (variant "polished").
The .xlsx files are copies of the .jsonl files (checked) and are not read.
Rows share the IEEE document id across the four files: group = f"ieee:{id}". generator "chatgpt" (the paper does not
pin a model version).
"""
import os

from corpus.loaders._util import doc, read_jsonl

SOURCE = "CHEAT"

FILES = [("ieee-init", 0, "plain"), ("ieee-chatgpt-generation", 1, "plain"),
         ("ieee-chatgpt-polish", -1, "polished"), ("ieee-chatgpt-fusion", -1, "mixed_spans")]


def load(path):
    human, polish = {}, {}
    for name, label, variant in FILES:
        rel = f"data/{name}.jsonl"
        for i, r in enumerate(read_jsonl(os.path.join(path, rel))):
            t = r.get("abstract") or ""
            if not t.strip():
                continue
            rid = str(r.get("id"))
            v = variant
            if name == "ieee-init":
                human[rid] = t.strip()
            elif name == "ieee-chatgpt-polish":
                polish[rid] = t.strip()
            elif name == "ieee-chatgpt-fusion":
                if t.strip() == human.get(rid):
                    continue
                if t.strip() == polish.get(rid):
                    v = "polished"
            meta = {"ieee_id": rid, "title": r.get("title"), "keywords": r.get("keyword"), "kind": name.split("-")[-1]}
            yield doc(f"{rel}:{i}", t, label, "human" if label == 0 else "chatgpt", "abstract", subset=name,
                      group=f"ieee:{rid}", variant=v, **meta)

"""DNA-GPT (Yang et al., ICLR 2024): https://github.com/Xianjun-Yang/DNA-GPT.

The repo releases only the human side of its new datasets (get_data/): nature_paper.json (200 Nature
Communications {"title", "abstract"} records scraped in 2023, 19 duplicate abstracts) and reddit_eli5.jsonl (200
r/explainlikeimfive {"question", "human_answer"} pairs, answers 1200-5000 characters, 2022-2023). Both -> label 0
(abstract -> domain "abstract"; ELI5 answers -> "qa"). The model generations and regenerations the scripts write to
results/*.jsonl (GPT-3/3.5/4, LLaMA, GPT-NeoX) are not in the repo. Questions/titles are kept in meta.
"""
import json
import os

from corpus.loaders._util import doc, read_jsonl

SOURCE = "DNA-GPT"


def load(path):
    rel = "get_data/nature_paper.json"
    fp = os.path.join(path, rel)
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as fh:
            data = json.load(fh)
        for i, r in enumerate(data):
            t = r.get("abstract") or ""
            if t.strip():
                yield doc(f"{rel}:{i}", t, 0, "human", "abstract", subset="nature_paper", group=f"nature:{i}",
                          title=r.get("title"))
    rel = "get_data/reddit_eli5.jsonl"
    fp = os.path.join(path, rel)
    if os.path.exists(fp):
        for i, r in enumerate(read_jsonl(fp)):
            t = r.get("human_answer") or ""
            if t.strip():
                yield doc(f"{rel}:{i}", t, 0, "human", "qa", subset="reddit_eli5", group=f"eli5:{i}",
                          question=r.get("question"))

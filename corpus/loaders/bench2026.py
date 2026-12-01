"""2026 AI Detector Benchmark (mattc95/2026-AI-DETECTOR-BENCHMARK, pinned f802ae0).

data/human_detection_test.json: {"1".."500": {text, source (Pile-small sub-corpus), label "human", style,
perplexity_score}}; data/ai_detection_test.json: {"1".."500": {text, source (model), prompt, theme, label "ai"}}.
doc_id = the benchmark's own item key "<file stem>:<item id>" (as in its detector output files). The per-item
detector outputs (GPTHumanizer, GPTZero, ZeroGPT, Sapling) are only on Google Drive, not in the repo. The word-count
bucket is not stored in the data files; it is recomputed here with the benchmark's own rule (\\S+ tokens,
evaluate_detection_datasets.py word_bucket). AI items generated from the same prompt share a group.
"""
import hashlib
import os
import re

from corpus.loaders._util import doc, read_json

SOURCE = "2026-AI-DETECTOR-BENCHMARK"
CORPUS_SOURCE = "bench2026"

HUMAN_DOMAIN = {"Wikipedia (en)": "wiki", "OpenWebText2": "web", "Pile-CC": "web", "USPTO Backgrounds": "legal",
                "StackExchange": "qa", "NIH ExPorter": "abstract", "HackerNews": "social", "FreeLaw": "legal",
                "PubMed Abstracts": "abstract", "Enron Emails": "email", "PubMed Central": "academic",
                "ArXiv": "academic", "YoutubeSubtitles": "speech"}
AI_DOMAIN = {"blog": "web", "business": "report", "creative": "creative", "essay": "essay", "game": "creative",
             "health": "medical", "history": "essay", "law": "legal", "news": "news", "prd": "report",
             "speech": "speech", "story": "story"}


def word_bucket(text):
    n = len(re.findall(r"\S+", text or ""))
    if 50 <= n <= 200:
        return n, "50-200"
    if 200 < n <= 500:
        return n, "200-500"
    if 500 < n <= 1000:
        return n, "500-1000"
    return n, "other"


def load(path):
    for stem in ("human_detection_test", "ai_detection_test"):
        data = read_json(os.path.join(path, "data", f"{stem}.json"))
        for k in sorted(data, key=int):
            r = data[k]
            text = r["text"]
            n, bucket = word_bucket(text)
            meta = {"item_key": f"{stem}:{k}", "item_id": k, "dataset_label": r.get("label"), "word_count": n,
                    "word_bucket": bucket}
            if stem.startswith("human"):
                assert r["label"] == "human", (stem, k)
                meta.update(pile_source=r.get("source"), style=r.get("style"),
                            perplexity_score=r.get("perplexity_score"))
                yield doc(f"{stem}:{k}", text, 0, "human", HUMAN_DOMAIN.get(r.get("source"), "other"), subset=stem,
                          lang="en", **meta)
            else:
                assert r["label"] == "ai", (stem, k)
                prompt = r.get("prompt") or ""
                meta.update(prompt=prompt, theme=r.get("theme"))
                group = "prompt:" + hashlib.sha1(prompt.encode()).hexdigest()[:16] if prompt else None
                yield doc(f"{stem}:{k}", text, 1, r["source"], AI_DOMAIN.get(r.get("theme"), "other"), subset=stem,
                          group=group, lang="en", **meta)

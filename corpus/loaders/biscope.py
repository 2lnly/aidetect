"""BiScope (Guo et al., NeurIPS 2024): https://github.com/MarkGHX/BiScope (data also on HF HanxiGuo/BiScope_Data).

Files: Dataset/{task}/{task}_human.json (human) and Dataset/{task}/{task}_{model}.json (AI, a list of strings),
plus Paraphrased_Dataset/{task}/{task}_{model}.json (the same AI texts reworded by an LLM: "enhance the word
choices", label 1, variant "paraphrased"). Tasks: Arxiv (abstracts; AI written from the title/opening of the human
abstract), Yelp (reviews), Essay, Creative (WritingPrompts stories), Code (HumanEval prompt + solution).
Human records: Arxiv {"abs","title"}, Code [prompt, canonical_solution] (text = prompt + solution, as in the repo's
loader), Essay/Creative {"prompt","essay"}, Yelp str. Human texts have no paraphrased version.

group = f"{task}:{i}" where i is the index of the human sample the AI text was generated from. AI files with as
many items as the human file are index-aligned; shorter files (Gemini and one Claude file dropped failed
generations) are aligned with a monotone sequence alignment on word overlap (against the writing prompt for
Creative, the human text otherwise); meta["group_alignment"] says which.
"""
import json
import os
import re

from corpus.loaders._util import doc

SOURCE = "BiScope"

TASKS = ["Arxiv", "Code", "Creative", "Essay", "Yelp"]
DOMAIN = {"Arxiv": "abstract", "Code": "other", "Creative": "story", "Essay": "essay", "Yelp": "review"}
MODELS = ["claude-3-opus", "claude-3-sonnet", "gemini-1.0-pro", "gpt-3.5-turbo", "gpt-4-turbo-preview"]
_W = re.compile(r"[a-z]{4,}")


def _human_text(task, s):
    if task == "Arxiv":
        return s["abs"]
    if task == "Code":
        return s[0] + s[1]
    if task in ("Essay", "Creative"):
        return s.get("essay")
    return s


def _words(t):
    return set(_W.findall(t.lower()))


def _align(ai, ref):
    """Monotone alignment of the AI items to a subset of the reference items (ai is ref with items dropped):
    maximise the summed coverage |ai & ref| / |ref|. Returns the reference index of each AI item."""
    n, m = len(ref), len(ai)
    k = n - m
    neg = float("-inf")
    prev, back = None, []
    for j in range(m):
        cur, bk = [neg] * (k + 1), [0] * (k + 1)
        best, bd = neg, 0
        for d in range(k + 1):
            if j == 0:
                p, pd = 0.0, d
            else:
                if prev[d] > best:
                    best, bd = prev[d], d
                p, pd = best, bd
            h = ref[j + d]
            cur[d] = p + len(ai[j] & h) / (len(h) or 1)
            bk[d] = pd
        back.append(bk)
        prev = cur
    d = max(range(k + 1), key=lambda x: prev[x])
    out = []
    for j in range(m - 1, -1, -1):
        out.append(j + d)
        d = back[j][d]
    return out[::-1]


def load(path):
    for task in TASKS:
        rel = f"Dataset/{task}/{task}_human.json"
        with open(os.path.join(path, rel), encoding="utf-8") as fh:
            human = json.load(fh)
        htexts = [_human_text(task, s) for s in human]
        for i, (s, t) in enumerate(zip(human, htexts)):
            meta = {"task": task, "index": i}
            if task == "Arxiv":
                meta["title"] = s.get("title")
            if task in ("Essay", "Creative"):
                meta["prompt"] = s.get("prompt")
            yield doc(f"{rel}:{i}", t, 0, "human", DOMAIN[task], subset=task, group=f"{task}:{i}", **meta)
        ref = None
        for folder, variant in (("Dataset", "plain"), ("Paraphrased_Dataset", "paraphrased")):
            for model in MODELS:
                rel = f"{folder}/{task}/{task}_{model}.json"
                fp = os.path.join(path, rel)
                if not os.path.exists(fp):
                    continue
                with open(fp, encoding="utf-8") as fh:
                    ai = json.load(fh)
                if len(ai) == len(htexts):
                    idx, how = list(range(len(ai))), "index"
                elif len(ai) < len(htexts):
                    if ref is None:
                        ref = [_words(s["prompt"] if task == "Creative" else t) for s, t in zip(human, htexts)]
                    idx, how = _align([_words(a) for a in ai], ref), "content"
                else:
                    idx, how = [None] * len(ai), "none"
                for j, (t, hi) in enumerate(zip(ai, idx)):
                    if not isinstance(t, str) or not t.strip():
                        continue
                    meta = {"task": task, "index": j, "group_alignment": how}
                    if variant == "paraphrased":
                        meta["attack"] = "llm_paraphrase"
                        meta["paraphraser"] = "LLM rewording ('enhance word choices'), presumably by the generating model"
                    yield doc(f"{rel}:{j}", t, 1, model, DOMAIN[task], subset=f"{task}" if variant == "plain"
                              else f"{task}_paraphrased", group=None if hi is None else f"{task}:{hi}",
                              variant=variant, **meta)

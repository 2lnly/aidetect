"""EXPLORATION (not a decision; docs/ROBUSTNESS.md 4.1): does a "synonym-swap fingerprint" separate human from AI
text after synonym swapping? 200 AI and 200 human training rows (random.Random(0)), clean and synonym15-attacked
(seed 1); at every content word, whether the observed first token is among the observer's top-k predictions
(match) or a WordNet synonym of one of them (syn). Prints mean rates and AUROCs for k = 1, 5, 20.

  .venv/bin/python -I scripts/explore_fingerprint.py
"""
import random
import re

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus.attacks import ATTACKS, STOP
from corpus.build import read_jsonl
from corpus.corpora import CORPORA, ROOT, path

K = (1, 5, 20)
W = re.compile(r"[A-Za-z]+")


def main():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("fl", os.path.join(ROOT, "scripts", "explore_fingerprint_lib.py"))
    fl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fl)
    p = os.path.join(ROOT, "models", "qwen3-0.6b")
    tok = AutoTokenizer.from_pretrained(p)
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32).to("cuda").eval()
    pre = tok.convert_tokens_to_ids("<|endoftext|>")
    rows = [r for c in CORPORA for r in read_jsonl(path(c)) if r["split"] == "train"]
    rng = random.Random(0)
    ai = rng.sample([r for r in rows if r["label"] == 1], 200)
    hu = rng.sample([r for r in rows if r["label"] == 0], 200)

    def feats(text):
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = [pre] + e["input_ids"][:320]
        with torch.inference_mode():
            lg = m(input_ids=torch.tensor([ids]).cuda()).logits[0, :-1]
        topk = lg.topk(max(K)).indices.cpu().numpy()
        offs = e["offset_mapping"][:320]
        ends = np.array([o[1] for o in offs])
        starts = np.array([o[0] for o in offs])
        res = {k: [0, 0] for k in K}
        n = 0
        for mm in W.finditer(text):
            w = mm.group()
            if len(w) < 3 or w.lower() in STOP:
                continue
            t = int(np.searchsorted(ends, mm.start(), side="right"))
            if t >= len(offs) or starts[t] > mm.start():
                continue
            n += 1
            obs = e["input_ids"][t]
            sw = fl.synonyms(w)
            for k in K:
                cand = topk[t, :k]
                if obs in cand:
                    res[k][0] += 1
                    continue
                for c in cand:
                    pw = tok.decode([int(c)]).strip()
                    if len(pw) >= 3 and pw.isalpha() and pw.lower() != w.lower() and \
                            (pw.lower() in sw or w.lower() in fl.synonyms(pw)):
                        res[k][1] += 1
                        break
        d = max(n, 1)
        return {k: (res[k][0] / d, (res[k][0] + res[k][1]) / d, res[k][1] / d) for k in K}

    out = {}
    for name, rs, att in (("ai", ai, None), ("ai_syn", ai, "synonym15"), ("hu", hu, None), ("hu_syn", hu, "synonym15")):
        out[name] = [feats(ATTACKS[att](r["text"], random.Random(1)) if att else r["text"]) for r in rs]
    y = [0] * 200 + [1] * 200
    for k in K:
        for j, lab in ((0, "match"), (1, "match_syn"), (2, "syn")):
            v = {n: np.array([f[k][j] for f in out[n]]) for n in out}
            print(f"top{k:<2} {lab:9s} mean hu {v['hu'].mean():.3f} ai {v['ai'].mean():.3f} "
                  f"ai_syn {v['ai_syn'].mean():.3f} hu_syn {v['hu_syn'].mean():.3f} | AUROC hu-ai "
                  f"{roc_auc_score(y, np.r_[v['hu'], v['ai']]):.3f} hu-ai_syn {roc_auc_score(y, np.r_[v['hu'], v['ai_syn']]):.3f} "
                  f"hu_syn-ai_syn {roc_auc_score(y, np.r_[v['hu_syn'], v['ai_syn']]):.3f}")


if __name__ == "__main__":
    main()

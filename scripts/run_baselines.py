"""Run open detectors on the same documents as an evaluation set (REBUILD.md §8.6; comparison only).

  .venv/bin/python -I scripts/run_baselines.py --det desklib --set persuade        (one detector, one set per run)

- desklib: Desklib AI Text Detector v1.01 (desklib/ai-text-detector-v1.01). DeBERTa-v3-large with attention-masked
  mean pooling and one linear unit; P(AI) = sigmoid on the first 768 tokens; threshold 0.5. Its checkpoint names a
  custom class, so the class is defined here as on the model card and model.safetensors is loaded strictly (any
  missing or unexpected key aborts: a stock class would silently initialise random weights).
- openai-roberta: openai-community/roberta-base-openai-detector; P(AI) = softmax index 0 ("Fake") on the first 510
  tokens; threshold 0.5; safetensors only.
- Never trust_remote_code. Weights in models/baselines/<det>/ (revision recorded in the cache and _provenance.tsv).
- Cache: results/bench/baseline_<det>__<set>.json with the sha256 of each scored text and a `complete` flag.
"""
import argparse
import json
import os
import time

import numpy as np

from corpus.corpora import ROOT
from corpus.evalsets import load_set
from detector.textutil import sha256

REPOS = {"desklib": "desklib/ai-text-detector-v1.01", "openai-roberta": "openai-community/roberta-base-openai-detector"}


def load_desklib(d, device):
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    class DesklibAIDetectionModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)

        def forward(self, input_ids, attention_mask):
            h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            return self.classifier(pooled).squeeze(-1)

    cfg = AutoConfig.from_pretrained(d)
    model = DesklibAIDetectionModel(cfg)
    state = load_file(os.path.join(d, "model.safetensors"))
    res = model.load_state_dict(state, strict=True)  # raises on missing or unexpected keys
    assert not res.missing_keys and not res.unexpected_keys
    tok = AutoTokenizer.from_pretrained(d)
    model.to(device).eval()

    def score(texts):
        enc = tok(texts, truncation=True, max_length=768, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            return torch.sigmoid(model(enc["input_ids"], enc["attention_mask"])).float().cpu().numpy()
    return score


def load_roberta(d, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForSequenceClassification.from_pretrained(d, use_safetensors=True).to(device).eval()

    def score(texts):
        enc = tok(texts, truncation=True, max_length=510, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            return torch.softmax(model(**enc).logits.float(), -1)[:, 0].cpu().numpy()
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True, choices=sorted(REPOS))
    ap.add_argument("--set", required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    import torch
    from huggingface_hub import model_info, snapshot_download
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = os.path.join(ROOT, "models", "baselines", args.det)
    repo = REPOS[args.det]
    snapshot_download(repo, local_dir=d, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "spm*",
                                                          "tokenizer*", "merges*", "vocab*"])
    rev = model_info(repo).sha
    score = (load_desklib if args.det == "desklib" else load_roberta)(d, device)
    items = list(load_set(args.set))
    cp = os.path.join(ROOT, "results", "bench", f"baseline_{args.det}__{args.set}.json")
    cache = json.load(open(cp)) if os.path.exists(cp) else {"det": args.det, "repo": repo, "revision": rev, "docs": {}}
    todo = [(i, t) for i, t, _ in items if cache["docs"].get(i, {}).get("sha256") != sha256(t)]
    t0 = time.time()
    for b0 in range(0, len(todo), args.batch):
        part = todo[b0:b0 + args.batch]
        p = score([t for _, t in part])
        for (i, t), pi in zip(part, p):
            cache["docs"][i] = {"sha256": sha256(t), "p_ai": float(pi)}
    cache["complete"] = all(cache["docs"].get(i, {}).get("sha256") == sha256(t) for i, t, _ in items)
    cache["revision"] = rev
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    with open(cp + ".tmp", "w") as fh:
        json.dump(cache, fh)
    os.replace(cp + ".tmp", cp)
    labels = {i: m["label"] for i, _, m in items}
    ps = {i: cache["docs"][i]["p_ai"] for i in labels}
    for lab, name in ((0, "human"), (1, "ai"), (-1, "mixed")):
        v = [ps[i] > 0.5 for i in labels if labels[i] == lab]
        if v:
            print(f"{args.det} {args.set} {name}: {np.mean(v):.3f} flagged (n {len(v)})")
    print(f"done in {time.time() - t0:.0f}s, revision {rev[:12]}, complete={cache['complete']}")


if __name__ == "__main__":
    main()

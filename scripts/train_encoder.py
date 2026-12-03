"""Decision 011: ModernBERT-base fine-tuned per CV fold -> the out-of-fold stack input `enc.logit`.

  .venv/bin/python -I scripts/train_encoder.py --tag E1 [--model B] [--limit N]

Rows as in scripts/train.py (corpora minus the data audit's exclusions; model A drops frontier rows), plus the
"T" augmentation of decision 010 (data/processed/corpus_aug.jsonl: typo3, synonym15, para_qwen4b) on the training
rows. For each frozen CV fold an encoder trained on the other folds (original and augmented rows) scores that fold's
rows; a final encoder trained on every training row scores the test and mixed rows and is saved under
/data/aidetect/encoders/<tag>/ (safetensors, bf16), linked at results/encoders/<tag>. Logits are written to
results/feats/enc_<tag>.json ({row id: logit}; OOF for training and augmented rows, final model for the others).
Settings (decision 011): max 320 tokens, 1 epoch, AdamW lr 3e-5, 6% warm-up then linear decay, batch 32, bf16
autocast, binary cross-entropy weighted by the training weights (augmented rows: half their source row's), seed 0.
"""
import argparse
import json
import math
import os
import time

import numpy as np

from corpus.build import read_jsonl
from corpus.corpora import PROCESSED, ROOT, existing
from corpus.families import assign_folds, cv_family
from detector.model import balanced_weights

BASE = os.path.join(ROOT, "models", "attack", "modernbert-base")
STORE = "/data/aidetect/encoders"
AUG_ATTACKS = ("typo3", "synonym15", "para_qwen4b")


def rows_and_folds(model, limit=None):
    audit = json.load(open(os.path.join(PROCESSED, "audit.json")))
    excl, merges = set(audit["exclude"]), audit.get("cv_merges", {})
    rows = [r for p in existing() for r in read_jsonl(p) if r["id"] not in excl]
    train_all = [r for r in rows if r["split"] == "train" and r["label"] in (0, 1)]
    folds_map = assign_folds([cv_family(r, merges) for r in train_all])
    tr = [r for r in train_all if not (model == "A" and r["source"] == "frontier")]
    other = [r for r in rows if r["split"] in ("test", "mixed")]
    fam = [cv_family(r, merges) for r in tr]
    y = np.array([r["label"] for r in tr])
    w = balanced_weights(y, fam)
    folds = np.array([folds_map[f] for f in fam])
    pos = {r["id"]: i for i, r in enumerate(tr)}
    aug = [r for r in read_jsonl(os.path.join(PROCESSED, "corpus_aug.jsonl"))
           if r["meta"]["attack"] in AUG_ATTACKS and r["meta"]["aug_of"] in pos]
    si = np.array([pos[r["meta"]["aug_of"]] for r in aug], dtype=int)
    texts = [r["text"] for r in tr] + [r["text"] for r in aug]
    ids = [r["id"] for r in tr] + [r["id"] for r in aug]
    y = np.concatenate([y, y[si]])
    w = np.concatenate([w, 0.5 * w[si]])
    folds = np.concatenate([folds, folds[si]])
    if limit:  # code check on a sample
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(ids), size=min(limit, len(ids)), replace=False))
        texts, ids, y, w, folds = [texts[i] for i in keep], [ids[i] for i in keep], y[keep], w[keep], folds[keep]
        other = other[:limit // 4]
    return texts, ids, y, w, folds, other


def train_one(texts, y, w, seed, log):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).to("cuda")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    bs = 32
    steps = math.ceil(len(texts) / bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    order = np.random.default_rng(seed).permutation(len(texts))
    wn = w / w.mean()
    t0 = time.time()
    for s in range(steps):
        idx = order[s * bs:(s + 1) * bs]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=320, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(**enc).logits.squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logit.float(), torch.tensor(y[idx], dtype=torch.float32, device="cuda"), reduction="none")
        loss = (loss * torch.tensor(wn[idx], dtype=torch.float32, device="cuda")).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % 500 == 0:
            log(f"    step {s}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    return model, tok


def predict(model, tok, texts):
    import torch
    out = np.zeros(len(texts))
    order = np.argsort([len(t) for t in texts])
    for b0 in range(0, len(texts), 128):
        idx = order[b0:b0 + 128]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=320, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out[idx] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", choices=["A", "B"], default="B")
    ap.add_argument("--limit", type=int, default=None, help="code check on a random sample (output not for use)")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)  # noqa: E731
    texts, ids, y, w, folds, other = rows_and_folds(args.model, args.limit)
    log(f"{len(ids)} training rows (with augmentation), {len(other)} test/mixed rows, folds {sorted(set(folds))}")
    logits = {}
    for k in sorted(set(folds)):
        te = folds == k
        model, tok = train_one([t for t, m in zip(texts, ~te) if m], y[~te], w[~te], seed=k, log=log)
        p = predict(model, tok, [t for t, m in zip(texts, te) if m])
        for i, v in zip(np.flatnonzero(te), p):
            logits[ids[i]] = float(v)
        log(f"  fold {k}: trained on {int((~te).sum())}, scored {int(te.sum())}")
        del model
    model, tok = train_one(texts, y, w, seed=99, log=log)
    for r, v in zip(other, predict(model, tok, [r["text"] for r in other])):
        logits[r["id"]] = float(v)
    tag = args.tag + ("_limit" if args.limit else "")
    d = os.path.join(STORE, f"{args.model}_{tag}")
    model.to(dtype=__import__("torch").bfloat16).save_pretrained(d, safe_serialization=True)
    tok.save_pretrained(d)
    link = os.path.join(ROOT, "results", "encoders", f"{args.model}_{tag}")
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not os.path.islink(link):
        os.symlink(d, link)
    out = os.path.join(ROOT, "results", "feats", f"enc_{args.model}_{tag}.json")
    with open(out + ".tmp", "w") as fh:
        json.dump(logits, fh)
    os.replace(out + ".tmp", out)
    log(f"wrote {out} ({len(logits)} logits) and {d}")


if __name__ == "__main__":
    main()

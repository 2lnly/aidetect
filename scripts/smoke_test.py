"""M1 smoke test: build a throwaway stub bundle with the real reader models and score texts end to end.

Not a detector: "human" rows are Python standard-library module docstrings and "AI" rows are short texts
Qwen3-1.7B writes here; folds are random. It only checks that every stage runs on real model output (scorer ->
features -> learned features -> LightGBM -> calibration -> thresholds -> API/CLI). Writes results/bundle_smoke/
(ignored by git).

  .venv/bin/python -I scripts/smoke_test.py
"""
import importlib
import os
import pkgutil
import random
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOPICS = ["the water cycle", "a school trip", "climate change", "the history of Rome", "photosynthesis",
          "social media and teenagers", "why homework matters", "a favourite book", "renewable energy", "friendship",
          "the French Revolution", "healthy eating", "volcanoes", "learning a language", "the internet",
          "space exploration", "recycling", "a rainy day", "the role of art", "sports at school"]
STYLES = ["a short paragraph", "a short essay paragraph for school", "a brief explanation", "a short opinion piece",
          "a paragraph a student might write"]


def human_texts(n):
    out = []
    for m in sorted(pkgutil.iter_modules(), key=lambda m: m.name):
        if m.name.startswith("_") or m.name in ("antigravity", "this", "idlelib", "turtledemo"):
            continue
        try:
            mod = importlib.import_module(m.name)
        except Exception:  # noqa: BLE001
            continue
        docs = [mod.__doc__] + [getattr(v, "__doc__", None) for k, v in sorted(vars(mod).items())
                                if isinstance(v, type) and getattr(v, "__module__", "") == m.name]
        for d in docs:
            d = d.strip() if isinstance(d, str) else ""
            if len(d.split()) >= 60 and d not in out:
                out.append(d)
        if len(out) >= n:
            break
    return out


def ai_texts(sc, n, seed=0):
    import torch
    rng = random.Random(seed)
    tok, model = sc.tokenizer, sc.models["P"]
    prompts = [f"Write {rng.choice(STYLES)} about {rng.choice(TOPICS)}." for _ in range(n)]
    out = []
    tok.padding_side = "left"
    for i in range(0, n, 25):
        batch = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for p in prompts[i:i + 25]]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(sc.device)
        torch.manual_seed(seed + i)
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=220, do_sample=True, temperature=1.0, top_p=0.95)
        out += [t.strip() for t in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    tok.padding_side = "right"
    return [t for t in out if len(t.split()) >= 60]


def main():
    from detector.api import AIDetector
    from detector.chunking import chunk_text
    from detector.features import direct_features, window_features, windows
    from detector.model import MODERN_SOURCES, StackedDetector, balanced_weights, save_bundle
    from detector.normalize import normalize
    from detector.scorer import PairScorer
    t0 = time.time()
    sc = PairScorer(f"{ROOT}/models/qwen3-0.6b", f"{ROOT}/models/qwen3-1.7b")
    hum = human_texts(160)
    ai = ai_texts(sc, 175)
    print(f"{len(hum)} human docstrings, {len(ai)} generated texts ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for label, texts in ((0, hum), (1, ai)):
        for t in texts:
            norm, _ = normalize(t)
            ch = chunk_text(norm, sc.tokenizer)
            if ch:
                rows.append((ch[0], label))
    texts = [r[0] for r in rows]
    y = np.array([r[1] for r in rows])
    recs = sc.score(texts)
    feats = [direct_features(r, t) for r, t in zip(recs, texts)]
    names = sorted(feats[0])
    X = {n: np.array([f[n] for f in feats]) for n in names}
    keys = sorted(recs[0]["hid"])
    H = {k: np.stack([r["hid"][k] for r in recs]).astype(np.float32) for k in keys}
    rng = np.random.default_rng(0)
    folds = rng.integers(0, 5, len(y))
    src = np.where(y == 1, "claude_gen", "stdlib")
    w = balanced_weights(y, [f"{s}:{f}" for s, f in zip(src, folds)])
    det = StackedDetector(names, keys)
    oof, _ = det.fit(X, texts, H, y, w, np.isin(src, MODERN_SOURCES), folds,
                     {"zs", "sty", "aux", "lex", "probe", "mprobe"})
    Xw, yw, ww = [], [], []
    for rec, t, yi, wi in zip(recs, texts, y, w):
        wins, _ = windows(t, rec)
        for _, _, ta, tb in wins:
            Xw.append(window_features(rec, ta, tb))
            yw.append(yi)
            ww.append(wi / len(wins))
    det.fit_windows(np.array(Xw), np.array(yw), np.array(ww))
    det.set_calibration(oof, y, y == 0, w, profiles={"school_essay": {}})
    det.scorer_config = sc.config()
    det.name, det.trained = "smoke-test stub (not a detector)", time.strftime("%Y-%m-%d")
    from sklearn.metrics import roc_auc_score
    fp = save_bundle(det, f"{ROOT}/results/bundle_smoke", report={"oof_auroc": roc_auc_score(y, oof), "n": len(y)})
    print(f"stub bundle {fp}: {len(y)} rows, {len(det.feat_names)} features, OOF AUROC {roc_auc_score(y, oof):.3f}",
          flush=True)
    d = AIDetector(f"{ROOT}/results/bundle_smoke", scorer=sc)
    samples = {"generated": ai_texts(sc, 3, seed=99)[0],
               "docstring": importlib.import_module("argparse").__doc__,
               "short": "Too short to score."}
    for name, t in samples.items():
        r = d.analyze(t, explain=True)
        print(f"{name}: verdict={r['verdict']!r} logit={r['logit']} prob={r['prob_ai']} chunks={len(r['chunks'])} "
              f"sentences={len(r['sentences'])} top={[f['feature'] for f in r['top_features'][:3]]}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

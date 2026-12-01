"""Test helpers that need no language model: a whitespace tokenizer, a fake scorer that returns records with the
real record layout, a synthetic corpus, and a small fitted StackedDetector built from them."""
import re
import zlib

import numpy as np

from .scorer import PAIRS

HUMAN_WORDS = ("i think the dog was kinda big and we went to school then my friend said it was cool but i dont know "
               "really because yesterday mom told us stuff about games lunch homework teacher bus rain").split()
AI_WORDS = ("additionally the landscape of education is crucial and it is essential to foster comprehensive insights "
            "moreover students navigate diverse challenges furthermore this underscores pivotal transformative "
            "potential ultimately").split()


class WSTokenizer:
    """Whitespace tokenizer with the Hugging Face call signature (input_ids and offset_mapping)."""

    def __call__(self, s, add_special_tokens=False, return_offsets_mapping=False):
        ms = list(re.finditer(r"\S+", s))
        out = {"input_ids": [zlib.crc32(m.group(0).encode()) % 1000 for m in ms]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in ms]
        return out


class FakeScorer:
    """Records with the PairScorer layout; texts with more AI_WORDS get higher log-probabilities, so a model
    fitted on them separates the classes."""

    def __init__(self, max_tokens=256, dims=(16, 32), n_samples=8):
        self.tokenizer = WSTokenizer()
        self.max_tokens, self.dims, self.n_samples = max_tokens, dims, n_samples
        self.layers = {"O": [1, 2], "P": [1, 2]}

    def config(self):
        return {"fake": True, "max_tokens": self.max_tokens}

    def score(self, texts):
        out = []
        for t in texts:
            enc = self.tokenizer(t, return_offsets_mapping=True)
            n = len(enc["input_ids"])
            if n > self.max_tokens:
                raise ValueError("chunk too long")
            words = [w.lower().strip(".,!?") for w in t.split()]
            ai = np.mean([w in AI_WORDS for w in words]) if words else 0.0
            rng = np.random.default_rng(zlib.crc32(t.encode()))
            rec = {"n": n, "ids": np.array(enc["input_ids"], np.int32),
                   "offsets": np.array(enc["offset_mapping"], np.int32).reshape(-1, 2),
                   "lp": {}, "rank": {}, "mu": {}, "s2": {}, "samp": {}, "hid": {}}
            for m in ("O", "P"):
                rec["lp"][m] = (rng.normal(-3.0 + 2.0 * ai, 1.0, n)).astype(np.float32)
                rec["rank"][m] = np.maximum(1, np.exp(-rec["lp"][m]).astype(np.int32))
            for ab in PAIRS:
                mu = rng.normal(-3.0, 0.5, n).astype(np.float32)
                rec["mu"][ab] = mu
                rec["s2"][ab] = (mu ** 2 + rng.uniform(0.5, 2.0, n)).astype(np.float32)
                rec["samp"][ab] = rng.normal(-3.0, 1.0, (n, self.n_samples)).astype(np.float16)
            for m, d in zip(("O", "P"), self.dims):
                for layer in self.layers[m]:
                    rec["hid"][f"{m}{layer}"] = (rng.normal(0, 1, d) + ai * np.linspace(-1, 1, d)).astype(np.float16)
            rec["lp_asst"] = (rec["lp"]["O"] + rng.normal(0.2 + ai, 0.3, n)).astype(np.float32)
            rec["rank_asst"] = np.maximum(1, rec["rank"]["O"] - 1).astype(np.int32)
            out.append(rec)
        return out


def synthetic_text(rng, ai, n_words=80):
    vocab = AI_WORDS if ai else HUMAN_WORDS
    words, out = [vocab[i] for i in rng.integers(0, len(vocab), n_words)], []
    for i, w in enumerate(words):
        out.append(w.capitalize() if i == 0 or out[-1].endswith(".") else w)
        if i % 11 == 10:
            out[-1] += "."
    return " ".join(out).rstrip(".") + "."


def synthetic_corpus(n_per_class=150, seed=0):
    """Rows like corpus rows (id, text, label, source, group) over 5 families per class."""
    rng = np.random.default_rng(seed)
    rows = []
    for label in (0, 1):
        for i in range(n_per_class):
            fam = i % 5
            src = ("student_academic" if fam == 0 else "ELLIPSE-Corpus" if fam == 1 else f"human{fam}") if label == 0 \
                else ("claude_gen" if fam < 2 else f"ai{fam}")
            rows.append({"id": f"{label}-{i}", "text": synthetic_text(rng, label), "label": label, "source": src,
                         "group": f"{src}:{fam}", "fold": fam})
    return rows


def fitted_stub_detector(n_per_class=150, seed=0, log=lambda *a, **k: None):
    """A StackedDetector fitted on the synthetic corpus with the fake scorer (every feature group)."""
    from .features import direct_features, window_features, windows
    from .model import MODERN_SOURCES, StackedDetector, balanced_weights
    rows = synthetic_corpus(n_per_class, seed)
    sc = FakeScorer()
    texts = [r["text"] for r in rows]
    recs = sc.score(texts)
    feats = [direct_features(rec, t) for rec, t in zip(recs, texts)]
    names = sorted(feats[0])
    X = {n: np.array([f[n] for f in feats]) for n in names}
    keys = sorted(recs[0]["hid"])
    H = {k: np.stack([r["hid"][k] for r in recs]).astype(np.float32) for k in keys}
    y = np.array([r["label"] for r in rows])
    src = np.array([r["source"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    w = balanced_weights(y, [r["group"] for r in rows])
    det = StackedDetector(names, keys, params={"num_threads": 2})
    oof, _ = det.fit(X, texts, H, y, w, np.isin(src, MODERN_SOURCES), folds,
                     {"zs", "sty", "aux", "lex", "probe", "mprobe"}, log=log)
    Xw, yw, ww = [], [], []
    for rec, t, yi, wi in zip(recs, texts, y, w):
        wins, _ = windows(t, rec)
        for _, _, ta, tb in wins:
            Xw.append(window_features(rec, ta, tb))
            yw.append(yi)
            ww.append(wi / len(wins))
    det.fit_windows(np.array(Xw), np.array(yw), np.array(ww))
    essays = (y == 0) & (src == "ELLIPSE-Corpus")
    det.set_calibration(oof, y, y == 0, w, references={"student writing": (y == 0) & (src == "student_academic")},
                        profiles={"school_essay": {"school essays": essays}})
    det.scorer_config = sc.config()
    det.name = "synthetic stub"
    return det, sc, oof, rows

"""Production API (REBUILD.md §5.8-5.9, FACTS §1.12-1.15).

    from detector.api import AIDetector
    det = AIDetector("bundle")
    r = det.analyze(text, sentences=True, explain=False, profile=None)

A document's score is the token-weighted mean of its chunk logits. Thresholds and calibration are fitted on single
chunks, so this is conservative for long documents (FACTS §1.13). Below 50 words of prose the detector abstains
("insufficient text", logit None).
"""
import os
import warnings

import numpy as np

from .chunking import MAX_TOKENS, chunk_spans, chunk_text  # noqa: F401  (chunk_text re-exported for scripts)
from .features import direct_features, window_features, windows
from .model import FPRS, INSUFFICIENT, load_bundle
from .normalize import normalize
from .prose import MIN_PROSE_WORDS, RELIABLE_WORDS, ProseView

GROUP_LABELS = {"zs": "zero-shot statistics", "aux": "assistant-context gain", "sty": "stylometry",
                "lex": "learned lexicon", "probe": "hidden-state probe", "mprobe": "modern hidden-state probe"}
DISCLAIMER = ("No detector is proof of AI use. Do not use this result as the only basis for an academic-integrity "
              "decision.")


class AIDetector:
    def __init__(self, bundle=None, device=None, scorer=None, model=None):
        bundle = bundle or os.environ.get("AIDETECTOR_BUNDLE", "bundle")
        if model is None:
            model, fp = load_bundle(bundle)
        else:
            fp = getattr(model, "fingerprint", "stub")
        self.model, self.fingerprint, self.bundle = model, fp, bundle
        cfg = dict(getattr(model, "scorer_config", {}) or {})
        if scorer is None:
            from .scorer import PairScorer
            want = cfg.get("device")
            scorer = PairScorer(**{**cfg, "device": device or want})
            if want and scorer.device.split(":")[0] != str(want).split(":")[0]:
                warnings.warn(f"bundle features came from device {want}, scoring on {scorer.device}: thresholds may "
                              "shift slightly")
        self.scorer = scorer
        self.max_tokens = cfg.get("max_tokens", MAX_TOKENS)
        self.encoder = None
        if "enc.logit" in getattr(model, "direct_names", []):  # decision 011: a fine-tuned encoder is a stack input
            self.encoder = self._load_encoder(getattr(model, "encoder_path", None), bundle)

    def _load_encoder(self, path, bundle):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if not path:
            raise ValueError("the bundle uses enc.logit but names no encoder")
        if not os.path.isabs(path):
            path = os.path.join(bundle, path)
        dev = self.scorer.device if hasattr(self.scorer, "device") else "cpu"
        tok = AutoTokenizer.from_pretrained(path)
        enc = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
        return tok, enc, dev

    def _encoder_logits(self, texts):
        import torch
        tok, enc, dev = self.encoder
        out = np.zeros(len(texts))
        for b0 in range(0, len(texts), 64):
            batch = tok(texts[b0:b0 + 64], truncation=True, max_length=320, padding=True, return_tensors="pt").to(dev)
            with torch.inference_mode():
                out[b0:b0 + 64] = enc(**batch).logits.squeeze(-1).float().cpu().numpy()
        return out

    def model_info(self):
        m = self.model
        return {"fingerprint": self.fingerprint, "schema_version": getattr(m, "schema_version", None),
                "trained": getattr(m, "trained", None), "name": getattr(m, "name", None),
                "profiles": m.profiles() if hasattr(m, "profiles") else ["default"]}

    def _features(self, texts, recs):
        X = {}
        rows = [direct_features(r, t) for r, t in zip(recs, texts)]
        for n in self.model.direct_names:
            X[n] = np.array([row.get(n, 0.0) for row in rows], dtype=float)
        if self.encoder is not None:
            X["enc.logit"] = self._encoder_logits(list(texts))
        H = {k: np.stack([r["hid"][k] for r in recs]).astype(np.float32) for k in self.model.probe_keys}
        L1 = self.model.apply_l1(self.model.l1_models, texts, H,
                                 [n for n in self.model.feat_names if n not in X])
        return X, L1

    def analyze(self, text, sentences=True, explain=False, profile=None):
        thr = self.model.thresholds_for(profile)  # validates the profile first (ValueError on an unknown one)
        norm, flags = normalize(text)
        view = ProseView(norm)
        n_prose = view.prose_words()
        counts = view.counts()
        res = {"profile": profile or "default", "model": self.model_info(), "evasion": flags,
               "n_words": len(norm.split()), "n_prose_words": n_prose,
               "unscored_lines": {k: v for k, v in counts.items() if k != "prose"},
               "thresholds": {str(f): thr[f] for f in FPRS}, "note": DISCLAIMER}
        if n_prose < MIN_PROSE_WORDS:
            return {**res, "verdict": INSUFFICIENT, "logit": None, "prob_ai": None, "human_percentile": None,
                    "frac_chunks_flagged": None, "chunks": [], "sentences": [], "top_features": [],
                    "reliability": f"fewer than {MIN_PROSE_WORDS} words of prose: no verdict"}
        spans = chunk_spans(norm, self.scorer.tokenizer, self.max_tokens, view)
        texts = [norm[a:b] for a, b in spans]
        recs = self.scorer.score(texts)
        X, L1 = self._features(texts, recs)
        logits = self.model.decision(X, L1)
        ntok = np.array([r["n"] for r in recs], dtype=float)
        logit = float((logits * ntok).sum() / ntok.sum())
        prob = float(self.model.prob(logit)[0])
        flagged = logits > thr[FPRS[-1]]
        res.update({"logit": logit, "prob_ai": prob, "verdict": self.model.verdict(logit, profile),
                    "human_percentile": self.model.human_percentile(logit),
                    "frac_chunks_flagged": float(flagged.mean()),
                    "reliability": "ok" if n_prose >= RELIABLE_WORDS else
                    f"under {RELIABLE_WORDS} words of prose: the score is unreliable"})
        cp = self.model.prob(logits)
        res["chunks"] = [{"start": a, "end": b, "n_tokens": int(r["n"]), "logit": float(l), "prob_ai": float(p),
                          "verdict": self.model.verdict(float(l), profile)}
                         for (a, b), r, l, p in zip(spans, recs, logits, cp)]
        res["sentences"] = self._sentences(spans, texts, recs) if sentences else []
        res["top_features"] = self._explain(X, L1, ntok) if explain else []
        return res

    def analyze_many(self, texts, profiles=(None,), chunk_batch=256):
        """Document-level results for many texts at once (no sentences, no explanations): the same normalisation,
        prose rule, chunking and token-weighted mean as `analyze`, with all chunks scored in large batches.
        Returns one dict per text: logit, prob_ai, human_percentile, frac_chunks_flagged, n_chunks, n_prose_words,
        and verdict_<profile> for each profile ("default" for None)."""
        for p in profiles:
            self.model.thresholds_for(p)
        docs, all_chunks = [], []
        for t in texts:
            norm, flags = normalize(t)
            view = ProseView(norm)
            n_prose = view.prose_words()
            if n_prose < MIN_PROSE_WORDS:
                docs.append((n_prose, flags, None))
                continue
            spans = chunk_spans(norm, self.scorer.tokenizer, self.max_tokens, view)
            idx = list(range(len(all_chunks), len(all_chunks) + len(spans)))
            all_chunks += [norm[a:b] for a, b in spans]
            docs.append((n_prose, flags, idx))
        logits = np.zeros(len(all_chunks))
        ntok = np.zeros(len(all_chunks))
        for b0 in range(0, len(all_chunks), chunk_batch):
            part = all_chunks[b0:b0 + chunk_batch]
            recs = self.scorer.score(part)
            X, L1 = self._features(part, recs)
            logits[b0:b0 + len(part)] = self.model.decision(X, L1)
            ntok[b0:b0 + len(part)] = [r["n"] for r in recs]
        out = []
        thr_possibly = self.model.thresholds[FPRS[-1]]
        for n_prose, flags, idx in docs:
            r = {"n_prose_words": n_prose, "evasion_suspected": bool(flags.get("evasion_suspected"))}
            if idx is None:
                r.update(logit=None, prob_ai=None, human_percentile=None, frac_chunks_flagged=None, n_chunks=0,
                         **{f"verdict_{p or 'default'}": INSUFFICIENT for p in profiles})
            else:
                lg, nt = logits[idx], ntok[idx]
                logit = float((lg * nt).sum() / nt.sum())
                r.update(logit=logit, prob_ai=float(self.model.prob(logit)[0]),
                         human_percentile=self.model.human_percentile(logit),
                         frac_chunks_flagged=float((lg > thr_possibly).mean()), n_chunks=len(idx),
                         **{f"verdict_{p or 'default'}": self.model.verdict(logit, p) for p in profiles})
            out.append(r)
        return out

    def _sentences(self, spans, texts, recs):
        wm = getattr(self.model, "window_model", None)
        if wm is None:
            return []
        out = []
        for (a, _), t, r in zip(spans, texts, recs):
            wins, sents = windows(t, r)
            if not wins:
                continue
            p = wm.predict(np.stack([window_features(r, ta, tb) for _, _, ta, tb in wins]))
            acc = np.zeros(len(sents))
            cnt = np.zeros(len(sents))
            for (i, j, _, _), pi in zip(wins, p):
                acc[i:j] += pi
                cnt[i:j] += 1
            for k, (s, e, _, _) in enumerate(sents):
                if cnt[k]:
                    out.append({"start": a + s, "end": a + e, "text": t[s:e], "prob_ai": float(acc[k] / cnt[k])})
        return out

    def _explain(self, X, L1, ntok, top=12):
        contrib = self.model.contributions(X, L1)  # (n_chunks, n_features + 1)
        w = ntok / ntok.sum()
        c = (contrib[:, :-1] * w[:, None]).sum(0)
        M = self.model.matrix(X, L1)
        vals = (M * w[:, None]).sum(0)
        order = np.argsort(-np.abs(c))[:top]
        out = []
        for j in order:
            name = self.model.feat_names[j]
            group = name.split(".", 1)[0]
            out.append({"feature": name, "group": GROUP_LABELS.get(group, group), "contribution": float(c[j]),
                        "value": float(vals[j]), "direction": "towards AI" if c[j] > 0 else "towards human"})
        return out

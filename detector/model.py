"""Stacked detector model: learned features, meta-model, calibration, thresholds, profiles, bundle I/O.

Recovered verbatim from the first build (archive/recovered_code/detector/model.py.fragments.md): `pick_thresholds`,
`Calibrated`, `SCHEMA_VERSION`, `MODERN_SOURCES`, `thresholds_for`; `threshold_at_fpr` with the guard of
REBUILD.md §7. The rest is rewritten from the specification (REBUILD.md §5.5-5.8) and decision 002.

The stack (REBUILD.md §5.6):
- direct features (zs, aux, sty; features.py);
- learned features, cross-fitted over family folds: `lex` (lexicon log-odds), `probe` (linear probes on pooled
  hidden states, fitted on every AI row) and `mprobe` (the same, fitted on humans vs current chat models only,
  `MODERN_SOURCES`);
- a LightGBM meta-classifier over all of them (colsample_bytree 0.5), with out-of-fold (OOF) meta scores;
- Platt calibration of the OOF meta score (equal-prior P(AI), "AI-likeness");
- thresholds from OOF scores of training humans (`pick_thresholds`), the school_essay profile.
"""
import hashlib
import json
import math
import os
import pickle
import re
import time
import warnings
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FPRS = (0.001, 0.01, 0.05)
TIERS = ("very likely AI-generated", "likely AI-generated", "possibly AI-generated / AI-assisted")
INCONCLUSIVE = "inconclusive (within the range of human writing)"
HUMAN = "likely human-written"
INSUFFICIENT = "insufficient text"
LEARNED_GROUPS = ("lex", "probe", "mprobe")
ALL_FEATURES = {"zs", "sty", "probe", "mprobe", "lex", "aux"}


def threshold_at_fpr(human_scores, fpr):
    """The score above which (strict `>`) at most `fpr` of the human scores lie. Abstentions (None) must be dropped
    by the caller; scores must be finite and 0 <= fpr < 1."""
    s = np.sort(np.asarray(human_scores, dtype=float))
    if len(s) == 0 or not np.isfinite(s).all() or not 0 <= fpr < 1:
        raise ValueError(f"threshold_at_fpr needs finite scores and 0 <= fpr < 1 (n={len(s)}, fpr={fpr})")
    k = int(np.ceil((1 - fpr) * len(s))) - 1
    return float(s[min(max(k, 0), len(s) - 1)])


def pick_thresholds(s, human_mask, references, fprs):
    """For each target FPR, the highest threshold over all training humans and the reference sets (each with at
    least 100 texts): ({fpr: threshold}, {fpr: name of the set that set it})."""
    refs = {"all training humans": human_mask, **(references or {})}
    thr, src = {}, {}
    for f in fprs:
        cand = {name: threshold_at_fpr(s[m], f) for name, m in refs.items() if np.asarray(m).sum() >= 100}
        if not cand:  # [new] guard: the recovered code failed here with an opaque max() error
            raise ValueError("pick_thresholds: no human reference set has at least 100 texts")
        name = max(cand, key=cand.get)
        thr[f], src[f] = cand[name], name
    return thr, src


class Calibrated:
    """Platt scaling of the meta-model's log-odds: smooth and monotone. (Isotonic regression
    gave coarse probability steps on small training sets.) The tier thresholds are set separately from human score
    quantiles; the calibrated P(AI) ("AI-likeness") is displayed and also sets the 50% line between
    "inconclusive" and "likely human-written"."""

    def fit(self, s, y, w=None):
        self.lr = LogisticRegression(C=1e4, max_iter=1000).fit(np.asarray(s).reshape(-1, 1), y, sample_weight=w)
        return self

    def __call__(self, s):
        x = np.atleast_1d(np.asarray(s, dtype=float))
        if "iso" in self.__dict__:  # bundles pickled before the switch to Platt scaling
            return self.iso.predict(x)
        return self.lr.predict_proba(x.reshape(-1, 1))[:, 1]


SCHEMA_VERSION = 3  # bump when fitted attributes change meaning; AIDetector warns on a mismatch
# training sources of current (2025-26) chat-model text, for the modern probes
MODERN_SOURCES = ("claude_gen", "frontier", "redteam")


# ------------------------------------------------------------------------------------------------ training weights
def balanced_weights(y, families, cap=10.0):
    """Equal total weight per class; within a class, equal weight per family (each family's rows share its mass),
    with no row weighing more than `cap` times its class's mean row weight. Weights sum to len(y)."""
    y, families = np.asarray(y), np.asarray(families)
    w = np.zeros(len(y))
    classes = [c for c in (0, 1) if (y == c).any()]
    for c in classes:
        m = y == c
        fam = families[m]
        cnt = Counter(fam)
        raw = np.array([1.0 / cnt[f] for f in fam])
        mean = raw.mean()
        for _ in range(1000):  # clip at cap x the mean until the clipped mean is stable
            new_mean = np.minimum(raw, cap * mean).mean()
            if abs(new_mean - mean) <= 1e-15 * mean:
                break
            mean = new_mean
        raw = np.minimum(raw, cap * mean)
        w[m] = raw / raw.sum() * (len(y) / len(classes))
    return w


# --------------------------------------------------------------------------------------------- learned features
LEX_RE = re.compile(r"[a-z][a-z']*")


def lex_tokens(text):
    return LEX_RE.findall(text.lower())


class Lexicon:
    """Data-driven lexicon: smoothed log-odds of each word's document frequency in AI vs human training rows
    (rows weighted by the training weights), keeping words in at least `min_df` rows; features are the mean
    log-odds of a text's words and the rates of strongly AI / strongly human words."""
    names = ("lex.mean", "lex.sum_sqrt", "lex.ai_rate", "lex.hu_rate")

    def fit(self, texts, y, w, min_df=5, max_words=5000, prior=1.0):
        y, w = np.asarray(y), np.asarray(w, dtype=float)
        df, dfw = Counter(), {0: Counter(), 1: Counter()}
        for t, c, wi in zip(texts, y, w):
            for tok in set(lex_tokens(t)):
                df[tok] += 1
                dfw[int(c)][tok] += wi
        W = {c: w[y == c].sum() for c in (0, 1)}
        mean_w = w.mean()
        a = prior * mean_w  # pseudo-count in units of an average row
        lo = {}
        for tok, d in df.items():
            if d < min_df:
                continue
            p1 = (dfw[1][tok] + a) / (W[1] + 2 * a)
            p0 = (dfw[0][tok] + a) / (W[0] + 2 * a)
            lo[tok] = math.log(p1 / (1 - p1)) - math.log(p0 / (1 - p0))
        keep = sorted(lo, key=lambda k: -abs(lo[k]) * math.log(df[k]))[:max_words]
        self.logodds = {k: lo[k] for k in keep}
        return self

    def transform(self, texts):
        out = np.zeros((len(texts), 4))
        for i, t in enumerate(texts):
            toks = lex_tokens(t)
            v = np.array([self.logodds.get(k, 0.0) for k in toks]) if toks else np.zeros(1)
            out[i] = (v.mean(), v.sum() / math.sqrt(len(v)), (v > 1.0).mean() * 100, (v < -1.0).mean() * 100)
        return out


class Probe:
    """L2 logistic regression on standardised pooled hidden states; C chosen by inner CV over the given inner
    folds (weighted log-loss), from `C_GRID`."""
    C_GRID = (0.003, 0.03, 0.3)

    def fit(self, X, y, w, inner=None, C=None, max_iter=3000):
        X = np.asarray(X, dtype=np.float32)
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        if C is None:
            C = self.choose_C(Z, y, w, inner) if inner is not None else 0.03
        self.C = C
        self.lr = LogisticRegression(C=C, max_iter=max_iter).fit(Z, y, sample_weight=w)
        return self

    def choose_C(self, Z, y, w, inner):
        folds = [f for f in np.unique(inner)]
        if len(folds) < 2:
            return 0.03
        best = None
        for C in self.C_GRID:
            loss, tot = 0.0, 0.0
            for f in folds[:3]:
                te = inner == f
                tr = ~te
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    lr = LogisticRegression(C=C, max_iter=1000).fit(Z[tr], y[tr], sample_weight=w[tr])
                p = np.clip(lr.predict_proba(Z[te])[:, 1], 1e-6, 1 - 1e-6)
                loss += -(w[te] * (y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))).sum()
                tot += w[te].sum()
            if tot and (best is None or loss / tot < best[0]):
                best = (loss / tot, C)
        return best[1] if best else 0.03

    def decision(self, X):
        return self.lr.decision_function(self.scaler.transform(np.asarray(X, dtype=np.float32)))


# --------------------------------------------------------------------------------------------- meta-model
LGBM_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=20,
                   colsample_bytree=0.5, subsample=1.0, reg_lambda=0.0, verbose=-1, deterministic=True,
                   force_row_wise=True, seed=0, num_threads=16)
MAX_ROUNDS, PATIENCE = 3000, 100


def fit_lgbm(M, y, w, n_rounds, params=None):
    import lightgbm as lgb
    p = {**LGBM_PARAMS, **(params or {})}
    return lgb.train(p, lgb.Dataset(M, label=y, weight=w, free_raw_data=False), num_boost_round=int(n_rounds))


def best_rounds(Mtr, ytr, wtr, Mva, yva, wva, params=None):
    """Number of boosting rounds by early stopping on a validation fold (weighted log-loss)."""
    import lightgbm as lgb
    p = {**LGBM_PARAMS, **(params or {}), "metric": "binary_logloss"}
    dtr = lgb.Dataset(Mtr, label=ytr, weight=wtr)
    dva = lgb.Dataset(Mva, label=yva, weight=wva, reference=dtr)
    b = lgb.train(p, dtr, num_boost_round=MAX_ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return max(int(b.best_iteration or MAX_ROUNDS), 10)


class WindowModel:
    """Sentence window model: logistic regression on features of windows of 3 consecutive sentences
    (features.window_features); a sentence's local P(AI) is the mean over the windows that contain it."""

    def fit(self, Xw, yw, ww):
        self.scaler = StandardScaler().fit(Xw)
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(self.scaler.transform(Xw), yw, sample_weight=ww)
        return self

    def predict(self, Xw):
        return self.lr.predict_proba(self.scaler.transform(np.atleast_2d(Xw)))[:, 1]


class StackedDetector:
    def __init__(self, feat_names, probe_keys, meta="lgbm", params=None):
        self.direct_names = list(feat_names)  # zs/aux/sty names, in column order
        self.probe_keys = list(probe_keys)
        self.meta, self.params = meta, dict(params or {})
        self.schema_version = SCHEMA_VERSION

    # ----- learned features
    def l1_names(self, groups=None):
        groups = set(LEARNED_GROUPS if groups is None else groups)
        names = []
        if "lex" in groups:
            names += list(Lexicon.names)
        if "probe" in groups:
            names += [f"probe.{k}" for k in self.probe_keys]
        if "mprobe" in groups:
            names += [f"mprobe.{k}" for k in self.probe_keys]
        return names

    @staticmethod
    def fit_l1(texts, H, y, w, modern, folds, groups, probe_keys):
        """Fit the learned-feature models on the given rows. Returns {"lex": Lexicon, "probe": {k: Probe},
        "mprobe": {k: Probe}}. `folds` (fold id per row) are the inner folds for choosing C."""
        from joblib import Parallel, delayed
        out = {}
        if "lex" in groups:
            out["lex"] = Lexicon().fit(texts, y, w)
        jobs = []
        if "probe" in groups:
            jobs += [("probe", k, np.ones(len(y), bool)) for k in probe_keys]
        if "mprobe" in groups:
            jobs += [("mprobe", k, (y == 0) | modern) for k in probe_keys]

        def one(kind, k, sel):
            if sel.sum() < 10 or len(np.unique(y[sel])) < 2:
                return kind, k, None
            return kind, k, Probe().fit(H[k][sel], y[sel], w[sel], inner=folds[sel])

        res = Parallel(n_jobs=min(len(jobs), 16) or 1)(delayed(one)(*j) for j in jobs)
        for kind, k, p in res:
            out.setdefault(kind, {})[k] = p
        return out

    @staticmethod
    def apply_l1(models, texts, H, names):
        """{name: values} of the learned features for the given rows."""
        out = {}
        if "lex" in models:
            v = models["lex"].transform(texts)
            for j, n in enumerate(Lexicon.names):
                out[n] = v[:, j]
        for kind in ("probe", "mprobe"):
            for k, p in models.get(kind, {}).items():
                out[f"{kind}.{k}"] = p.decision(H[k]) if p is not None else np.zeros(len(texts))
        return {n: out[n] for n in names if n in out}

    def matrix(self, X, L1, idx=None):
        cols = []
        for n in self.feat_names:
            v = (X if n in X else L1)[n]
            cols.append(np.asarray(v if idx is None else v[idx], dtype=float))
        return np.column_stack(cols).astype(float)

    # ----- fitting
    def fit(self, X, texts, H, y, w, modern, folds, groups_used, log=print, fit_mask=None):
        """Cross-fit the stack. X: {direct name: (n,)}, texts: chunk texts, H: {probe key: (n, d)}, y: labels,
        w: training weights, modern: bool mask of MODERN_SOURCES rows, folds: fold id per row (families never
        straddle folds). fit_mask: rows used for fitting (default all); the other rows are score-only: they get
        out-of-fold scores but no model is fitted on them (decision 010). Returns the OOF meta scores; sets every
        fitted attribute except calibration/thresholds."""
        y, w, folds, modern = np.asarray(y), np.asarray(w, float), np.asarray(folds), np.asarray(modern, bool)
        fm = np.ones(len(y), bool) if fit_mask is None else np.asarray(fit_mask, bool)
        groups_used = set(groups_used)
        l1_names = self.l1_names(groups_used & set(LEARNED_GROUPS))
        self.feat_names = self.direct_names + l1_names
        fold_ids = sorted(np.unique(folds))
        K = len(fold_ids)
        n = len(y)
        texts = list(texts)
        # 1. learned features out of fold
        oof_l1 = {nm: np.zeros(n) for nm in l1_names}
        t0 = time.time()
        for k in fold_ids:
            te = folds == k
            tr = ~te & fm
            idx_tr = np.flatnonzero(tr)
            m = self.fit_l1([texts[i] for i in idx_tr], {kk: v[tr] for kk, v in H.items()}, y[tr], w[tr],
                            modern[tr], folds[tr], groups_used, self.probe_keys)
            idx_te = np.flatnonzero(te)
            vals = self.apply_l1(m, [texts[i] for i in idx_te], {kk: v[te] for kk, v in H.items()}, l1_names)
            for nm, v in vals.items():
                oof_l1[nm][te] = v
            log(f"  L1 fold {k}: {te.sum()} rows, {time.time() - t0:.0f}s")
        idx_fm = np.flatnonzero(fm)
        self.l1_models = self.fit_l1([texts[i] for i in idx_fm], {kk: v[fm] for kk, v in H.items()}, y[fm], w[fm],
                                     modern[fm], folds[fm], groups_used, self.probe_keys)
        self.probe_C = {f"{kind}.{k}": p.C for kind in ("probe", "mprobe")
                        for k, p in self.l1_models.get(kind, {}).items() if p is not None}
        # 2. number of boosting rounds: early stopping in each outer fold (on the next fold inside its training part);
        #    the median is then used for every fold model and for the shipped model, so that OOF scores (and the
        #    thresholds and calibration fitted on them) are on the shipped model's scale (decision 002, corrected)
        rounds = []
        for i, k in enumerate(fold_ids):
            te = folds == k
            va = (folds == fold_ids[(i + 1) % K]) & fm
            fit_rows = ~te & ~va & fm
            rounds.append(best_rounds(self.matrix(X, oof_l1, fit_rows), y[fit_rows], w[fit_rows],
                                      self.matrix(X, oof_l1, va), y[va], w[va], self.params))
        self.n_rounds = int(np.median(rounds))
        self.fold_rounds = rounds
        log(f"  early-stopping rounds per fold {rounds}; all models use {self.n_rounds}")
        # 3. out-of-fold meta scores, every fold model with the same number of rounds
        oof_meta = np.zeros(n)
        for k in fold_ids:
            te = folds == k
            ft = ~te & fm
            b = fit_lgbm(self.matrix(X, oof_l1, ft), y[ft], w[ft], self.n_rounds, self.params)
            oof_meta[te] = b.predict(self.matrix(X, oof_l1, te), raw_score=True)
        self.booster = fit_lgbm(self.matrix(X, oof_l1, fm), y[fm], w[fm], self.n_rounds, self.params)
        self.oof_l1 = None  # not kept in the bundle
        return oof_meta, oof_l1

    def fit_windows(self, Xw, yw, ww):
        self.window_model = WindowModel().fit(Xw, yw, ww) if len(np.unique(yw)) == 2 else None

    # ----- calibration and thresholds
    def set_calibration(self, oof_meta, y, human_mask, w, references=None, profiles=None):
        """Platt calibration on the OOF meta scores; default thresholds over all training humans and the reference
        sets; a profile's thresholds over all training humans and its own references."""
        self.calibrator = Calibrated().fit(oof_meta, y, w)
        self.thresholds, self.threshold_source = pick_thresholds(oof_meta, human_mask, references, FPRS)
        self.profile_thresholds, self.profile_source = {}, {}
        for name, refs in (profiles or {}).items():
            self.profile_thresholds[name], self.profile_source[name] = pick_thresholds(oof_meta, human_mask, refs, FPRS)
        self.human_scores = np.sort(np.asarray(oof_meta)[np.asarray(human_mask)])

    def thresholds_for(self, profile=None):
        """The operating thresholds: the default (every reference set; profile None, "" or "default") or a named profile's."""
        if not profile or profile == "default":
            return self.thresholds
        pt = getattr(self, "profile_thresholds", {})
        if profile not in pt:
            raise ValueError(f"unknown profile {profile!r}; this bundle has {sorted(pt) or 'none'}")
        return pt[profile]

    def profiles(self):
        return ["default"] + sorted(getattr(self, "profile_thresholds", {}))

    # ----- inference
    def decision(self, X, L1):
        return self.booster.predict(self.matrix(X, L1), raw_score=True)

    def contributions(self, X, L1):
        """TreeSHAP contributions (n, n_features + 1; last column the bias) of the meta-model."""
        return self.booster.predict(self.matrix(X, L1), pred_contrib=True)

    def prob(self, logit):
        return self.calibrator(logit)

    def human_percentile(self, logit):
        return float(np.searchsorted(self.human_scores, logit, side="left") / len(self.human_scores))

    def verdict(self, logit, profile=None):
        t = self.thresholds_for(profile)
        if logit is None:
            return INSUFFICIENT
        for f, name in zip(FPRS, TIERS):
            if logit > t[f]:
                return name
        return INCONCLUSIVE if float(self.prob(logit)[0]) >= 0.5 else HUMAN


# ------------------------------------------------------------------------------------------------- bundle I/O
def save_bundle(det, path, report=None):
    """Write model.pkl (atomic), fingerprint.txt and report.json into `path`; returns the fingerprint."""
    os.makedirs(path, exist_ok=True)
    tmp = os.path.join(path, "model.pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(det, fh, protocol=pickle.HIGHEST_PROTOCOL)
    fp = hashlib.sha256(open(tmp, "rb").read()).hexdigest()[:16]
    os.replace(tmp, os.path.join(path, "model.pkl"))
    with open(os.path.join(path, "fingerprint.txt"), "w") as fh:
        fh.write(fp + "\n")
    if report is not None:
        report = {**report, "fingerprint": fp}
        with open(os.path.join(path, "report.json.tmp"), "w") as fh:
            json.dump(report, fh, indent=1, default=_json_default)
        os.replace(os.path.join(path, "report.json.tmp"), os.path.join(path, "report.json"))
    return fp


def load_bundle(path):
    """(StackedDetector, fingerprint). The fingerprint is recomputed from model.pkl."""
    p = os.path.join(path, "model.pkl")
    raw = open(p, "rb").read()
    fp = hashlib.sha256(raw).hexdigest()[:16]
    det = pickle.loads(raw)
    if getattr(det, "schema_version", None) != SCHEMA_VERSION:
        warnings.warn(f"bundle schema {getattr(det, 'schema_version', None)} != code schema {SCHEMA_VERSION}")
    return det, fp


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

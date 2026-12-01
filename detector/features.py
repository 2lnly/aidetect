"""Direct (not learned) features of one chunk: `zs`, `aux` and `sty` (REBUILD.md §5.5, FACTS §1.6).

- zs: log-likelihood, log-rank, entropy, LRR, GLTR buckets, Binoculars (both orientations), Fast-DetectGPT analytic
  (all 4 orientations) and its sampling form, per-token curvature quantiles, Lastde and Lastde++, DivEye surprisal
  moments, spectral/autocorrelation of surprisal.
- aux: the assistant-context gain: how much more likely the observer finds the chunk as its own chat reply than as
  a plain document.
- sty: sentence-length burstiness, lexical diversity, punctuation, formatting, function-word profile, sloppiness
  markers, LLM-vocabulary lexicons and typography (decision 002).

Every name is "<group>.<feature>". The learned groups (`lex`, `probe`, `mprobe`) are in model.py.
`window_features` gives the small feature vector of the sentence window model.
"""
import math
import re
from collections import Counter

import numpy as np

from .chunking import sentence_spans
from .scorer import PAIRS

EPS = 1e-6
GLTR_BINS = ((1, 1), (2, 10), (11, 100), (101, 1000), (1001, None))
CURV_Q = (10, 25, 50, 75, 90)
LASTDE_SCALES = (1, 2, 3, 4)


# ---------------------------------------------------------------------------------------------------------- zs
def _moments(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return 0.0, 0.0, 0.0, 0.0
    m, s = x.mean(), x.std()
    if s < EPS:
        return float(m), float(s), 0.0, 0.0
    z = (x - m) / s
    return float(m), float(s), float((z ** 3).mean()), float((z ** 4).mean() - 3.0)


def _hist_entropy(x, bins=20):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2 or x.max() - x.min() < EPS:
        return 0.0
    c, _ = np.histogram(x, bins=bins)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum() / math.log(bins))


def diversity_entropy(x, m=3, bins=10):
    """Normalised Shannon entropy of the cosine similarities of consecutive m-dim delay embeddings (Lastde)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < m + 2:
        return 0.0
    E = np.lib.stride_tricks.sliding_window_view(x, m)
    a, b = E[:-1], E[1:]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    c, _ = np.histogram(np.clip(cos, -1, 1), bins=bins, range=(-1.0, 1.0))
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum() / math.log(bins))


def multiscale_de(x, scales=LASTDE_SCALES):
    x = np.asarray(x, dtype=np.float64)
    out = []
    for s in scales:
        xs = np.convolve(x, np.ones(s) / s, mode="valid") if s > 1 else x
        out.append(diversity_entropy(xs))
    return np.asarray(out)


def lastde(x):
    """Lastde-style score: mean log-likelihood over the mean multiscale diversity entropy (decision 002)."""
    mde = multiscale_de(x)
    return float(np.mean(x) / max(mde.mean(), 1e-3)), float(mde.mean()), float(mde.std())


def _acf(z, lag):
    if len(z) <= lag + 1:
        return 0.0
    return float((z[:-lag] * z[lag:]).mean())


def zs_features(rec):
    f = {}
    lp, rk, mu, s2, samp = rec["lp"], rec["rank"], rec["mu"], rec["s2"], rec.get("samp", {})
    for m in ("O", "P"):
        x = lp[m].astype(np.float64)
        lr = np.log(rk[m].astype(np.float64))
        f[f"ll_{m}"] = float(x.mean())
        f[f"logrank_{m}"] = float(lr.mean())
        f[f"entropy_{m}"] = float(-mu[m + m].mean())
        f[f"lrr_{m}"] = float(-x.mean() / max(lr.mean(), 1e-3))
        f[f"lp_std_{m}"] = float(x.std())
        for q in (10, 50, 90):
            f[f"lp_q{q}_{m}"] = float(np.percentile(x, q))
        r = rk[m]
        for lo, hi in GLTR_BINS:
            sel = (r >= lo) if hi is None else ((r >= lo) & (r <= hi))
            f[f"gltr_{lo}_{hi or 'inf'}_{m}"] = float(sel.mean())
        # DivEye surprisal moments
        S = -x
        mS, sS, kS, uS = _moments(S)
        f[f"div_mean_{m}"], f[f"div_std_{m}"], f[f"div_skew_{m}"], f[f"div_kurt_{m}"] = mS, sS, kS, uS
        d1 = np.diff(S)
        m1, s1, k1, u1 = _moments(d1)
        f[f"div_d1_absmean_{m}"] = float(np.abs(d1).mean()) if len(d1) else 0.0
        f[f"div_d1_std_{m}"], f[f"div_d1_skew_{m}"], f[f"div_d1_kurt_{m}"] = s1, k1, u1
        d2 = np.diff(S, 2)
        f[f"div_d2_std_{m}"] = float(d2.std()) if len(d2) else 0.0
        f[f"div_d2_entropy_{m}"] = _hist_entropy(d2)
        # spectral / autocorrelation of surprisal
        z = (S - S.mean()) / (S.std() + EPS)
        for lag in (1, 2, 3, 5, 8):
            f[f"acf{lag}_{m}"] = _acf(z, lag)
        if len(z) >= 8:
            pw = np.abs(np.fft.rfft(z))[1:] ** 2
            pw = pw / (pw.sum() + EPS)
            k = len(pw)
            f[f"spec_low_{m}"] = float(pw[:max(1, k // 10)].sum())
            f[f"spec_mid_{m}"] = float(pw[max(1, k // 10):k // 2].sum())
            f[f"spec_high_{m}"] = float(pw[k // 2:].sum())
            f[f"spec_flat_{m}"] = float(np.exp(np.log(pw + 1e-12).mean()) / (pw.mean() + 1e-12))
            f[f"spec_centroid_{m}"] = float((pw * np.arange(1, k + 1)).sum() / k)
        else:
            for k_ in ("low", "mid", "high", "flat", "centroid"):
                f[f"spec_{k_}_{m}"] = 0.0
        # Lastde
        f[f"lastde_{m}"], f[f"lastde_mde_mean_{m}"], f[f"lastde_mde_std_{m}"] = lastde(x)
    # Binoculars, both orientations: log-perplexity of one model over the cross-perplexity of the other's
    # distribution under it (Hans et al. 2024: ppl by the performer, x-ppl = -sum_v O(v) log P(v)).
    f["binoc_OP"] = float((-lp["P"]).mean() / max((-mu["OP"]).mean(), EPS))
    f["binoc_PO"] = float((-lp["O"]).mean() / max((-mu["PO"]).mean(), EPS))
    # Fast-DetectGPT analytic, 4 orientations (A sampling, B scoring), sampling form and curvature quantiles
    for ab in PAIRS:
        b = ab[1]
        x = lp[b].astype(np.float64)
        m_ = mu[ab].astype(np.float64)
        v = np.clip(s2[ab].astype(np.float64) - m_ ** 2, 1e-8, None)
        f[f"fdgpt_{ab}"] = float((x - m_).sum() / math.sqrt(v.sum()))
        f[f"fdgpt_mean_{ab}"] = float((x - m_).mean())
        zt = (x - m_) / np.sqrt(v)
        for q in CURV_Q:
            f[f"curv_q{q}_{ab}"] = float(np.percentile(zt, q))
        if ab in samp:
            sm = samp[ab].astype(np.float64)  # (n, K)
            f[f"samp_pct_{ab}"] = float((sm < x[:, None]).mean())
            tot = sm.sum(0)
            f[f"sfdgpt_{ab}"] = float((x.sum() - tot.mean()) / max(tot.std(), EPS))
            # Lastde++: Lastde of the text against Lastde of the K sampled sequences
            ld = np.array([lastde(sm[:, k])[0] for k in range(sm.shape[1])])
            f[f"lastdepp_{ab}"] = float((lastde(x)[0] - ld.mean()) / max(ld.std(), EPS))
    f["ll_diff_PO"] = f["ll_P"] - f["ll_O"]
    f["log_ntok"] = float(math.log(rec["n"]))
    return {f"zs.{k}": v for k, v in f.items()}


# --------------------------------------------------------------------------------------------------------- aux
def aux_features(rec):
    if rec.get("lp_asst") is None:
        return {}
    a = rec["lp_asst"].astype(np.float64)
    p = rec["lp"]["O"].astype(np.float64)
    g = a - p
    k = min(16, len(g))
    f = {"gain_mean": g.mean(), "gain_median": np.median(g), "gain_std": g.std(),
         "gain_q10": np.percentile(g, 10), "gain_q90": np.percentile(g, 90), "gain_pos": (g > 0).mean(),
         "gain_first16": g[:k].mean(), "gain_rest": g[k:].mean() if len(g) > k else g.mean(),
         "asst_ll": a.mean(), "asst_logrank": np.log(rec["rank_asst"].astype(np.float64)).mean(),
         "gain_logrank": np.log(rec["rank"]["O"].astype(np.float64)).mean()
         - np.log(rec["rank_asst"].astype(np.float64)).mean()}
    return {f"aux.{k}": float(v) for k, v in f.items()}


# --------------------------------------------------------------------------------------------------------- sty
FUNCTION_WORDS = ("the of and to a in is that it for as with was on be by this are not or at from but have an they "
                  "which you we he she his her their i my our can will would could should there been has if so also "
                  "more than these its when what all one about into may such very just really because").split()
# Fixed list chosen before any data was seen (decision 002): words whose use rose sharply with chat models
# (excess-vocabulary studies of 2024-25, e.g. Kobak et al.), split into rarer and common markers.
LLM_RARE = set(("delve delves delving delved tapestry intricate intricacies showcasing showcase showcases underscore "
                "underscores underscoring meticulous meticulously commendable multifaceted nuanced embark embarking "
                "testament vibrant seamless seamlessly holistic paramount resonate resonates resonating unwavering "
                "intertwined interplay elevate elevating empower empowering boasts captivating realm realms "
                "transformative invaluable bustling labyrinth beacon symphony enigmatic noteworthy adept fostering "
                "foster fosters garner garnered harness harnessing illuminate illuminating insightful pivotal "
                "groundbreaking navigate navigating navigates ever-evolving strategically streamline").split())
LLM_COMMON = set(("crucial additionally furthermore moreover notably ultimately overall essential vital significant "
                  "significantly comprehensive enhance enhancing ensure ensuring robust leverage leveraging landscape "
                  "insights valuable potential key journey embrace profound various diverse innovative dynamic "
                  "highlight highlights highlighting emphasize emphasizes crucially fundamental thereby").split())
LLM_PHRASES = ("it is important to note", "it's important to note", "it is worth noting", "it's worth noting",
               "plays a crucial role", "plays a vital role", "plays a significant role", "in today's",
               "a testament to", "serves as a", "stands as a", "in conclusion", "in summary", "not only",
               "on the other hand", "a wide range of", "a variety of", "when it comes to", "the realm of",
               "dive into", "in the realm", "rich tapestry", "navigate the", "ever-changing", "in essence")
TEXTSPEAK = set("u ur im dont cant wont didnt doesnt thats idk lol gonna wanna kinda alot isnt ive youre theyre".split())
CONTRACTION_RE = re.compile(r"\b\w+'(s|t|re|ve|ll|d|m)\b", re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
TOKEN_RE = re.compile(r"\w+")


def _rate(count, n_words):
    return 100.0 * count / max(n_words, 1)


def _mattr(ws, window=50):
    if len(ws) < 2:
        return 1.0
    if len(ws) <= window:
        return len(set(ws)) / len(ws)
    c = Counter(ws[:window])
    vals = [len(c)]
    for i in range(window, len(ws)):
        c[ws[i]] += 1
        old = ws[i - window]
        c[old] -= 1
        if c[old] == 0:
            del c[old]
        vals.append(len(c))
    return float(np.mean(vals) / window)


def sty_features(text):
    f = {}
    ws = [w.lower() for w in WORD_RE.findall(text)]
    n = len(ws)
    toks = TOKEN_RE.findall(text)
    # sentences and burstiness
    sents = [text[a:b] for a, b, _ in sentence_spans(text)]
    sl = np.array([len(TOKEN_RE.findall(s)) for s in sents if TOKEN_RE.search(s)] or [0], dtype=np.float64)
    f["n_sent"] = float(len(sl))
    f["sent_len_mean"] = float(sl.mean())
    f["sent_len_std"] = float(sl.std())
    f["sent_len_cv"] = float(sl.std() / (sl.mean() + EPS))
    f["sent_len_max"] = float(sl.max())
    f["sent_len_min"] = float(sl.min())
    f["sent_short"] = float((sl < 8).mean())
    f["sent_long"] = float((sl > 30).mean())
    f["sent_len_absdiff"] = float(np.abs(np.diff(sl)).mean()) if len(sl) > 1 else 0.0
    # lexical diversity and word length
    wl = np.array([len(w) for w in ws] or [0], dtype=np.float64)
    f["word_len_mean"] = float(wl.mean())
    f["word_len_std"] = float(wl.std())
    f["long_words"] = float((wl >= 8).mean())
    f["ttr100"] = len(set(ws[:100])) / max(min(n, 100), 1)
    f["mattr50"] = _mattr(ws)
    cnt = Counter(ws)
    f["hapax"] = sum(1 for c in cnt.values() if c == 1) / max(n, 1)
    f["yule_k"] = 1e4 * (sum(c * c for c in cnt.values()) - n) / max(n * n, 1)
    # punctuation per 100 words
    for name, ch in (("comma", ","), ("semicolon", ";"), ("colon", ":"), ("exclam", "!"), ("question", "?"),
                     ("paren", "("), ("quote", '"'), ("apos", "'"), ("hyphen", "-"), ("slash", "/")):
        f[f"p_{name}"] = _rate(text.count(ch), n)
    f["p_period"] = _rate(len(re.findall(r"(?<!\.)\.(?!\.)", text)), n)
    f["p_ellipsis"] = _rate(text.count("..."), n)
    # typography
    curly = sum(text.count(c) for c in "“”‘’")
    straight = text.count('"') + text.count("'")
    f["typo_curly_share"] = curly / max(curly + straight, 1)
    f["typo_curly"] = _rate(curly, n)
    f["typo_emdash"] = _rate(text.count("—"), n)
    f["typo_endash"] = _rate(text.count("–"), n)
    f["typo_spaced_hyphen"] = _rate(text.count(" - "), n)
    f["typo_double_hyphen"] = _rate(text.count("--"), n)
    f["typo_nonascii"] = sum(ord(c) > 127 for c in text) / max(len(text), 1)
    f["typo_double_space"] = _rate(text.count("  "), n)
    f["typo_bullet_char"] = _rate(sum(text.count(c) for c in "•·▪►"), n)
    f["typo_oxford_comma"] = _rate(len(re.findall(r", (and|or) ", text)), n)
    # formatting
    lines = [l for l in text.split("\n") if l.strip()]
    nl = max(len(lines), 1)
    f["fmt_bullets"] = sum(bool(re.match(r"\s*([-*•]|\d+[.)])\s", l)) for l in lines) / nl
    f["fmt_md_heading"] = sum(bool(re.match(r"\s*#{1,6}\s", l)) for l in lines) / nl
    f["fmt_bold"] = _rate(text.count("**") // 2, n)
    f["fmt_colon_lines"] = sum(l.rstrip().endswith(":") for l in lines) / nl
    f["fmt_short_lines"] = sum(len(TOKEN_RE.findall(l)) <= 6 for l in lines) / nl
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    f["fmt_paras_per100"] = _rate(len(paras), n)
    f["fmt_lines_per100"] = _rate(len(lines), n)
    plen = np.array([len(TOKEN_RE.findall(p)) for p in paras], dtype=np.float64)
    f["fmt_para_len_cv"] = float(plen.std() / (plen.mean() + EPS)) if len(paras) > 1 else 0.0
    # function words
    for w in FUNCTION_WORDS:
        f[f"fw_{w}"] = _rate(cnt.get(w, 0), n)
    # LLM vocabulary
    low = text.lower()
    f["llm_rare"] = _rate(sum(c for w, c in cnt.items() if w in LLM_RARE), n)
    f["llm_common"] = _rate(sum(c for w, c in cnt.items() if w in LLM_COMMON), n)
    f["llm_phrases"] = _rate(sum(low.count(p) for p in LLM_PHRASES), n)
    # sloppiness markers
    f["slop_lower_i"] = _rate(len(re.findall(r"(?<![\w'])i(?![\w'])", text)), n)
    starts = [s.strip()[:1] for s in sents if s.strip()]
    f["slop_lower_start"] = sum(c.islower() for c in starts) / max(len(starts), 1)
    f["slop_space_before_punct"] = _rate(len(re.findall(r"\w [,.;:!?](\s|$)", text)), n)
    f["slop_no_space_after"] = _rate(len(re.findall(r"[a-z][,;:][A-Za-z]|[a-z]\.[A-Z][a-z]", text)), n)
    f["slop_repeat_punct"] = _rate(len(re.findall(r"([!?,])\1", text)), n)
    f["slop_doubled_word"] = _rate(sum(1 for a, b in zip(ws, ws[1:]) if a == b and a not in ("had", "that")), n)
    f["slop_allcaps"] = _rate(sum(1 for w in toks if len(w) >= 3 and w.isupper() and w.isalpha()), n)
    f["slop_contractions"] = _rate(len(CONTRACTION_RE.findall(text)), n)
    f["slop_textspeak"] = _rate(sum(cnt.get(w, 0) for w in TEXTSPEAK), n)
    f["slop_digits"] = _rate(sum(1 for w in toks if w.isdigit()), n)
    f["n_words"] = float(n)
    return {f"sty.{k}": float(v) for k, v in f.items()}


def direct_features(rec, text):
    """zs + aux + sty features of one chunk."""
    return {**zs_features(rec), **aux_features(rec), **sty_features(text)}


# --------------------------------------------------------------------------------------- sentence window model
WINDOW_FEATURES = ("ll_O", "ll_P", "ent_O", "ent_P", "binoc_OP", "curv_OP", "curv_PP", "logrank_O", "gain",
                   "log_n")


def window_features(rec, a, b):
    """Features of tokens a..b-1 of a chunk record (the sentence window model)."""
    sl = slice(a, b)
    lpO, lpP = rec["lp"]["O"][sl].astype(np.float64), rec["lp"]["P"][sl].astype(np.float64)
    out = [lpO.mean(), lpP.mean(), -rec["mu"]["OO"][sl].mean(), -rec["mu"]["PP"][sl].mean(),
           (-lpP).mean() / max((-rec["mu"]["OP"][sl]).mean(), EPS)]
    for ab in ("OP", "PP"):
        m_ = rec["mu"][ab][sl].astype(np.float64)
        v = np.clip(rec["s2"][ab][sl].astype(np.float64) - m_ ** 2, 1e-8, None)
        out.append(((rec["lp"][ab[1]][sl] - m_) / np.sqrt(v)).mean())
    out.append(np.log(rec["rank"]["O"][sl].astype(np.float64)).mean())
    out.append((rec["lp_asst"][sl] - rec["lp"]["O"][sl]).mean() if rec.get("lp_asst") is not None else 0.0)
    out.append(math.log(max(b - a, 1)))
    return np.asarray(out, dtype=np.float64)


def sentence_token_ranges(text, offsets):
    """[(char_start, char_end, tok_start, tok_end)] of the sentences of a chunk, given its token offsets."""
    out = []
    starts = offsets[:, 0]
    ends = offsets[:, 1]
    for s, e, _ in sentence_spans(text):
        ta = int(np.searchsorted(ends, s, side="right"))
        tb = int(np.searchsorted(starts, e, side="left"))
        if tb > ta:
            out.append((s, e, ta, tb))
    return out


def windows(text, rec, size=3):
    """Sentence windows of a chunk: [(first sentence index, last+1, tok_start, tok_end)], plus the sentence list."""
    sents = sentence_token_ranges(text, rec["offsets"])
    if not sents:
        return [], sents
    k = min(size, len(sents))
    return [(i, i + k, sents[i][2], sents[i + k - 1][3]) for i in range(len(sents) - k + 1)], sents

"""Formula checks and chunking / normalisation / prose invariants. No language model is loaded.

  .venv/bin/python -I tests/test_core.py      (or .venv/bin/python -m pytest tests)
"""
import math

import numpy as np

from detector.chunking import chunk_spans, chunk_text, sentence_spans
from detector.features import aux_features, direct_features, lastde, sty_features, window_features, windows, zs_features
from detector.model import (Calibrated, StackedDetector, balanced_weights, pick_thresholds, threshold_at_fpr)
from detector.normalize import normalize
from detector.prose import MIN_PROSE_WORDS, ProseView, is_prose, line_kind
from detector.testing import FakeScorer, WSTokenizer, fitted_stub_detector
from detector.textutil import Index, h, shingles


# ------------------------------------------------------------------------------------------------ formulas
def _toy_stats(seed=0, n=12, V=7):
    import torch
    from detector.scorer import token_stats
    g = torch.Generator().manual_seed(seed)
    logits = {"O": torch.randn(n, V, generator=g) * 2, "P": torch.randn(n, V, generator=g) * 2}
    ids = torch.randint(0, V, (n,), generator=g)
    st = token_stats(logits, ids, n_samples=16, generator=torch.Generator().manual_seed(1))
    return {k: v.double().numpy() for k, v in logits.items()}, ids.numpy(), {**st, "n": n}


def _logsoftmax(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def test_token_stats_brute_force():
    logits, ids, st = _toy_stats()
    lp = {m: _logsoftmax(v) for m, v in logits.items()}
    n, V = logits["O"].shape
    for m in ("O", "P"):
        for t in range(n):
            assert abs(st["lp"][m][t] - lp[m][t, ids[t]]) < 1e-5
            assert st["rank"][m][t] == 1 + sum(lp[m][t, v] > lp[m][t, ids[t]] for v in range(V))
    for a in ("O", "P"):
        for b in ("O", "P"):
            for t in range(n):
                pa = np.exp(lp[a][t])
                mu = sum(pa[v] * lp[b][t, v] for v in range(V))
                s2 = sum(pa[v] * lp[b][t, v] ** 2 for v in range(V))
                assert abs(st["mu"][a + b][t] - mu) < 1e-4 and abs(st["s2"][a + b][t] - s2) < 1e-3
            assert st["samp"][a + b].shape == (n, 16)


def test_binoculars_and_fast_detectgpt_brute_force():
    logits, ids, st = _toy_stats(seed=3)
    lp = {m: _logsoftmax(v) for m, v in logits.items()}
    n, V = logits["O"].shape
    f = zs_features(st)
    # Binoculars: log-perplexity under the performer over the cross-perplexity -sum_v O(v) log P(v)
    ppl = -np.mean([lp["P"][t, ids[t]] for t in range(n)])
    xppl = -np.mean([sum(np.exp(lp["O"][t, v]) * lp["P"][t, v] for v in range(V)) for t in range(n)])
    assert abs(f["zs.binoc_OP"] - ppl / xppl) < 1e-4
    ppl2 = -np.mean([lp["O"][t, ids[t]] for t in range(n)])
    xppl2 = -np.mean([sum(np.exp(lp["P"][t, v]) * lp["O"][t, v] for v in range(V)) for t in range(n)])
    assert abs(f["zs.binoc_PO"] - ppl2 / xppl2) < 1e-4
    # Fast-DetectGPT analytic: (sum_t log B(x_t) - sum_t E_A[log B]) / sqrt(sum_t Var_A[log B])
    for a in ("O", "P"):
        for b in ("O", "P"):
            num, var = 0.0, 0.0
            for t in range(n):
                pa = np.exp(lp[a][t])
                e = sum(pa[v] * lp[b][t, v] for v in range(V))
                var += sum(pa[v] * (lp[b][t, v] - e) ** 2 for v in range(V))
                num += lp[b][t, ids[t]] - e
            assert abs(f[f"zs.fdgpt_{a}{b}"] - num / math.sqrt(var)) < 1e-3, (a, b)


def test_feature_values_finite():
    _, _, st = _toy_stats(seed=5, n=40, V=11)
    st["lp_asst"] = st["lp"]["O"] + 0.1
    st["rank_asst"] = st["rank"]["O"]
    f = {**zs_features(st), **aux_features(st)}
    assert all(np.isfinite(v) for v in f.values())
    assert abs(f["aux.gain_mean"] - 0.1) < 1e-5
    s = sty_features("This is a sentence. Here is another one, and a third! Delve into the tapestry.")
    assert all(np.isfinite(v) for v in s.values()) and s["sty.llm_rare"] > 0
    ld, mde, _ = lastde(np.linspace(-5, -1, 30))
    assert np.isfinite(ld) and 0 <= mde <= 1


# ---------------------------------------------------------------------------------------- normalisation
def test_normalize_idempotent_and_flags():
    samples = ["Plain text.\r\nNew line<br>and<p>para</p>&nbsp;x",
               "Th​is w‌ord h⁠as hidden ch​ars and аpple and Cоca",
               "Odd spaces here　and nbsp",
               "﻿BOM, soft­hyphen, emoji \U0001F468‍\U0001F469, Москва and α-helix",
               "Full-width ＡＢＣ and ﬁ ligature…", "＜ｂｒ＞ full-width br", "a\n\n\n\n\nb   \n c"]
    for s in samples:
        n1, _ = normalize(s)
        n2, f2 = normalize(n1)
        assert n1 == n2, (s, n1, n2)
        assert not f2["zero_width_in_words"] and not f2["lookalike_letters"]
    n, f = normalize(samples[1])
    assert "This word has hidden chars and apple and Coca" == n
    assert f["zero_width_in_words"] == 4 and f["lookalike_letters"] == 2 and f["evasion_suspected"]
    n, f = normalize(samples[2])
    assert n == "Odd spaces here and nbsp" and f["odd_spaces"] == 3
    n, f = normalize(samples[3])
    assert "Москва" in n and "α-helix" in n and "­" in n and "‍" in n and n.startswith("﻿")
    assert not f["evasion_suspected"]
    n, _ = normalize(samples[0])
    assert n == "Plain text.\nNew line\nand\n\npara\n\n x" or n.startswith("Plain text.\nNew line\nand")
    assert "\n\n\n" not in normalize(samples[6])[0]


# ------------------------------------------------------------------------------------------------- prose
def test_prose_filter_kinds():
    assert line_kind("| a | b | c |") == "table"
    assert line_kind("12.5  13.7  14.2  99") == "table"
    assert line_kind("def f(x): return x + 1") == "code"
    assert line_kind("for (int i = 0; i < n; i++) {") == "code"
    assert line_kind("\\frac{a}{b} + \\sqrt{c}") == "equation"
    assert line_kind("x = 3y + 2") == "equation"
    assert line_kind("Smith, J. (2019). The title of the work. Journal of Things, 3(2), pp. 1-10.") == "reference"
    assert line_kind("[3] Doe, A. Something. Proceedings of X, 2018.") == "reference"
    assert line_kind("This is an ordinary sentence about the experiment and its results.") == "prose"
    assert line_kind("Introduction") == "prose"


def test_repeated_paragraphs_not_scored():
    p = "The results show that the reaction rate doubles when the temperature rises by ten degrees."
    text = f"{p}\n\nAnother paragraph with different words entirely in it today.\n\n{p}\n\nShort.\n\nShort."
    v = ProseView(text)
    kinds = [s.kind for s in v.segments if s.kind != "blank"]
    assert kinds == ["prose", "prose", "repeat", "prose", "prose"]
    blocks = v.prose_blocks()
    assert len(blocks) == 1  # the two short lines after the repeat form a fragment under MIN_BLOCK_WORDS
    assert v.counts() == {"prose": 2, "repeat": 1, "fragment": 2}
    assert all(text[a:b].strip() == text[a:b] for a, b in blocks)


def test_reference_section_and_fences():
    text = ("Essay text here that is long enough to matter for this test.\n\n```\nprint(1)\n```\n\n"
            "More prose after the code block, long enough to be scored.\n\nReferences\n\nAnything after this heading is a reference.")
    v = ProseView(text)
    assert v.counts() == {"prose": 2, "code": 3, "reference": 2}
    assert [text[a:b] for a, b in v.prose_blocks()] == ["Essay text here that is long enough to matter for this test.",
                                                        "More prose after the code block, long enough to be scored."]


def test_fragments_between_code_lines_not_scored():
    text = "A real paragraph of prose that is long enough to count as a block here.\n>>> x = f(1)\nok\n>>> y = 2\n"
    v = ProseView(text)
    assert [text[a:b] for a, b in v.prose_blocks()] == [text.split("\n")[0]] and v.counts()["fragment"] == 1
    single = "Just a few words."
    assert ProseView(single).prose_blocks() == [(0, len(single))]  # the only block is kept (abstention decides)


def test_abstention_threshold():
    assert not is_prose(" ".join(["word"] * (MIN_PROSE_WORDS - 1)))
    assert is_prose(" ".join(["word"] * MIN_PROSE_WORDS))


# ------------------------------------------------------------------------------------------------ chunking
def _essay(n_par=12, words=40):
    rng = np.random.default_rng(0)
    vocab = "the cat sat on a mat while students wrote long essays about climate change and history".split()
    pars = []
    for p in range(n_par):
        sents = []
        for s in range(4):
            sents.append(" ".join(vocab[i] for i in rng.integers(0, len(vocab), words // 4)).capitalize() + ".")
        pars.append(" ".join(sents))
    return "\n\n".join(pars)


def test_chunks_are_exact_substrings_within_limit():
    tok = WSTokenizer()
    text = _essay() + "\n\n| a | b |\n| 1 | 2 |\n\n" + _essay(3)
    v = ProseView(text)
    spans = chunk_spans(text, tok, 60, v)
    blocks = v.prose_blocks()
    for a, b in spans:
        c = text[a:b]
        assert c == c.strip() and len(tok(c)["input_ids"]) <= 60
        assert any(ba <= a and b <= bb for ba, bb in blocks)  # never crosses a non-prose line
        assert "|" not in c
    assert chunk_text(text, tok, 60) == [text[a:b] for a, b in spans]
    # chunks cover all prose words in order and do not overlap
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    covered = sum(len(text[a:b].split()) for a, b in spans)
    assert covered == v.prose_words() or covered == sum(len(text[a:b].split()) for a, b in blocks)


def test_chunks_end_at_paragraph_boundaries_when_possible():
    tok = WSTokenizer()
    text = _essay(10, 40)  # paragraphs of 40 words; limit 100 -> two paragraphs per chunk
    spans = chunk_spans(text, tok, 100)
    ends = [b for _, b in spans]
    assert all(e == len(text) or text[e:e + 2] == "\n\n" for e in ends)


def test_long_sentence_cut_at_word_boundary():
    tok = WSTokenizer()
    text = " ".join("w" + chr(97 + i % 26) + chr(97 + (i // 26) % 26) for i in range(500)) + "."
    spans = chunk_spans(text, tok, 128)
    assert all(len(text[a:b].split()) <= 128 for a, b in spans)
    assert " ".join(text[a:b] for a, b in spans) == text


def test_sentence_spans():
    t = "Dr. Smith went home. He said: \"Yes!\" Then left...\nNew line here\n\nNew para."
    s = [(t[a:b], p) for a, b, p in sentence_spans(t)]
    assert s[0][0] == "Dr. Smith went home." and s[1][0] == 'He said: "Yes!"'
    assert s[-1] == ("New para.", True) and ("New line here", True) in s


# ----------------------------------------------------------------------------------------- thresholds
def test_threshold_at_fpr():
    s = np.arange(1, 1001, dtype=float)
    for f in (0.001, 0.01, 0.05):
        t = threshold_at_fpr(s, f)
        assert (s > t).mean() <= f and (s > t).sum() == round(f * 1000)
    assert threshold_at_fpr([3.0, 1.0, 2.0], 0.0) == 3.0
    for bad in ([], [1.0, float("nan")], [1.0, None]):
        try:
            threshold_at_fpr(bad, 0.01)
            raise AssertionError("no error")
        except (ValueError, TypeError):
            pass
    for f in (-0.1, 1.0):
        try:
            threshold_at_fpr([1.0, 2.0], f)
            raise AssertionError("no error")
        except ValueError:
            pass
    # never more than the target share above, for awkward n
    rng = np.random.default_rng(0)
    for n in (7, 99, 1486):
        x = rng.normal(size=n)
        for f in (0.001, 0.0025, 0.01, 0.05):
            assert (x > threshold_at_fpr(x, f)).mean() <= f + 1e-12


def test_pick_thresholds_takes_highest_reference():
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.normal(0, 1, 1000), rng.normal(2, 1, 200), rng.normal(5, 1, 50)])
    hum = np.zeros(len(s), bool)
    hum[:1200] = True
    ref_hi = np.zeros(len(s), bool)
    ref_hi[1000:1200] = True
    ref_small = np.zeros(len(s), bool)
    ref_small[1200:] = True  # under 100 texts: ignored
    thr, src = pick_thresholds(s, hum, {"student writing": ref_hi, "tiny": ref_small}, (0.01, 0.05))
    assert src[0.01] == "student writing" and thr[0.01] == threshold_at_fpr(s[ref_hi], 0.01)
    assert "tiny" not in src.values()


def test_calibrated_monotone():
    rng = np.random.default_rng(2)
    s = np.concatenate([rng.normal(-2, 1, 300), rng.normal(2, 1, 300)])
    y = np.r_[np.zeros(300), np.ones(300)]
    c = Calibrated().fit(s, y)
    p = c(np.linspace(-5, 5, 21))
    assert np.all(np.diff(p) > 0) and abs(c(0.0)[0] - 0.5) < 0.1


def test_balanced_weights():
    y = np.r_[np.zeros(100), np.ones(300)]
    fam = ["a"] * 90 + ["b"] * 10 + ["c"] * 290 + ["d"] * 10
    w = balanced_weights(y, fam, cap=10)
    assert abs(w[y == 0].sum() - w[y == 1].sum()) < 1e-6 and abs(w.sum() - len(y)) < 1e-6
    # equal family mass where the cap does not bind
    assert abs(w[:90].sum() - w[90:100].sum()) < 1e-6
    # the cap binds for the 10-row AI family: no row above 10x its class mean
    m1 = w[y == 1].mean()
    assert w[y == 1].max() <= 10 * m1 * (1 + 1e-6) and w[y == 1].max() > 9 * m1


# ------------------------------------------------------------------------------------- stack and windows
def test_stack_with_modern_probes():
    det, sc, oof, rows = fitted_stub_detector()
    y = np.array([r["label"] for r in rows])
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, oof) > 0.9
    assert {n.split(".")[0] for n in det.feat_names} >= {"zs", "sty", "aux", "lex", "probe", "mprobe"}
    assert set(det.l1_models["mprobe"]) == set(det.probe_keys) and det.n_rounds >= 10
    for f in (0.001, 0.01, 0.05):
        assert (det.human_scores > det.thresholds[f]).mean() <= f


def test_sentence_windows_and_features():
    sc = FakeScorer()
    text = "First sentence here. Second one is longer than the first. Third! Fourth sentence ends it."
    rec = sc.score([text])[0]
    wins, sents = windows(text, rec)
    assert len(sents) == 4 and len(wins) == 2
    assert [text[s:e] for s, e, _, _ in sents][2] == "Third!"
    for i, j, ta, tb in wins:
        assert 0 <= ta < tb <= rec["n"] and j - i == 3
        assert np.isfinite(window_features(rec, ta, tb)).all()
    one = "Only one sentence without an end"
    w1, s1 = windows(one, sc.score([one])[0])
    assert len(w1) == 1 and len(s1) == 1


def test_detector_end_to_end_with_stub():
    from detector.api import AIDetector
    det, sc, _, _ = fitted_stub_detector()
    d = AIDetector(model=det, scorer=sc)
    from detector.testing import synthetic_text
    rng = np.random.default_rng(9)
    ai = " ".join(synthetic_text(rng, 1) for _ in range(6))
    hu = " ".join(synthetic_text(rng, 0) for _ in range(6))
    ra, rh = d.analyze(ai, explain=True), d.analyze(hu, explain=True)
    assert ra["logit"] > rh["logit"] and ra["prob_ai"] > rh["prob_ai"]
    for r in (ra, rh):
        assert r["chunks"] and r["sentences"] and len(r["top_features"]) > 0 and r["model"]["fingerprint"]
        assert 0 <= r["human_percentile"] <= 1 and 0 <= r["frac_chunks_flagged"] <= 1
        for c in r["chunks"]:
            assert c["n_tokens"] <= 256
    short = d.analyze("Too short to score.")
    assert short["verdict"] == "insufficient text" and short["logit"] is None and short["profile"] == "default"


def test_index_and_shingles():
    a = "one two three four five six seven eight nine ten eleven twelve"
    assert len(shingles(a)) == 5 and shingles("too short") == set()
    idx = Index(min_shared=3)
    idx.add("x", a)
    assert idx.hits(a.upper()) == {"x": 5} and idx.hits("unrelated words entirely here now okay fine yes no") == {}
    assert h("abc") == h("abc") and isinstance(h("abc"), int)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_score_only_rows_change_nothing():
    """Decision 010: rows outside fit_mask get out-of-fold scores but leave every fit and every other score as
    without them."""
    import numpy as np
    from detector.features import direct_features
    from detector.model import MODERN_SOURCES, StackedDetector, balanced_weights
    from detector.testing import FakeScorer, synthetic_corpus
    rows = synthetic_corpus(80, 3)
    sc = FakeScorer()
    texts = [r["text"] for r in rows]
    recs = sc.score(texts)
    feats = [direct_features(rec, t) for rec, t in zip(recs, texts)]
    names = sorted(feats[0])
    keys = sorted(recs[0]["hid"])
    y = np.array([r["label"] for r in rows])
    src = np.array([r["source"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    w = balanced_weights(y, [r["group"] for r in rows])
    groups = {"zs", "sty", "aux", "lex", "probe", "mprobe"}

    def run(extra):
        n = len(rows) + extra
        idx = list(range(len(rows))) + list(range(extra))  # extra rows copy the first rows (same fold)
        X = {k: np.array([feats[i][k] for i in idx]) for k in names}
        H = {k: np.stack([recs[i]["hid"][k] for i in idx]).astype(np.float32) for k in keys}
        det = StackedDetector(names, keys, params={"num_threads": 1})
        oof, _ = det.fit(X, [texts[i] for i in idx], H, y[idx], w[idx], np.isin(src[idx], MODERN_SOURCES),
                         folds[idx], groups, log=lambda *a, **k: None, fit_mask=np.arange(n) < len(rows))
        return det, oof
    d0, o0 = run(0)
    d1, o1 = run(30)
    assert d0.n_rounds == d1.n_rounds and d0.fold_rounds == d1.fold_rounds
    np.testing.assert_allclose(o0, o1[:len(rows)])
    np.testing.assert_allclose(o1[len(rows):], o1[:30])  # a score-only copy scores like its source row

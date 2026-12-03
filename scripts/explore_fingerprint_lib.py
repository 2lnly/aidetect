"""EXPLORATION, NOT USED (see docs/ROBUSTNESS.md): perturbation-fingerprint features: word-level evidence that survives synonym swaps and typos.

At every content word of a chunk (letters only, at least 3 long, not a stop word), the observer model's top-1
prediction for the word's first token is compared with the word:
- match: the observed first token is the top-1 token;
- syn: not a match, the top-1 token is a whole WordNet word and a WordNet synonym of the observed word (either way);
- oov: the observed word is lower case and not in WordNet (misspellings and rare words).
Features (shares of content words): fp.match, fp.syn, fp.match_syn (= match + syn: a top-1 rate that a synonym swap
cannot lower), fp.oov, and fp.n_words (log of the number of content words). AI text whose words were swapped for
synonyms keeps a high fp.match_syn; the question decision 012 asks is how often human writers' words are synonyms
of the model's prediction.
"""
import math
import re

import numpy as np

NLTK_DATA = "/data/aidetect/nltk_data"
NAMES = ("fp.match", "fp.syn", "fp.match_syn", "fp.oov", "fp.n_words")
_WORD = re.compile(r"[A-Za-z]+")
_WN = None
_SYN_CACHE = {}


def _wordnet():
    global _WN
    if _WN is None:
        import nltk
        if NLTK_DATA not in nltk.data.path:
            nltk.data.path.insert(0, NLTK_DATA)
        from nltk.corpus import wordnet
        wordnet.ensure_loaded()
        _WN = wordnet
    return _WN


def synonyms(word):
    """Lower-case single-word lemma names of every synset of the word (all parts of speech, morphy applied)."""
    w = word.lower()
    if w not in _SYN_CACHE:
        wn = _wordnet()
        out = set()
        for syn in wn.synsets(w):
            out.update(n.lower() for n in syn.lemma_names() if "_" not in n)
        _SYN_CACHE[w] = out
    return _SYN_CACHE[w]


def in_wordnet(word):
    return bool(synonyms(word))


def chunk_features(text, offsets, ids, top1, tok_str, stop):
    """Features of one chunk. offsets: (n, 2) token char spans; ids: observed token ids; top1: top-1 predicted id
    for each observed token; tok_str: id -> decoded string."""
    starts = np.asarray(offsets)[:, 0]
    ends = np.asarray(offsets)[:, 1]
    n = match = syn = oov = 0
    for m in _WORD.finditer(text):
        w = m.group()
        if len(w) < 3 or w.lower() in stop:
            continue
        t = int(np.searchsorted(ends, m.start(), side="right"))  # first token ending after the word's start
        if t >= len(ids) or starts[t] > m.start():
            continue
        n += 1
        if w.islower() and not in_wordnet(w):
            oov += 1
        if ids[t] == top1[t]:
            match += 1
            continue
        p = tok_str(int(top1[t])).strip()
        if len(p) >= 3 and p.isalpha() and p.lower() != w.lower() and in_wordnet(p) and \
                (p.lower() in synonyms(w) or w.lower() in synonyms(p)):
            syn += 1
    d = max(n, 1)
    return {"fp.match": match / d, "fp.syn": syn / d, "fp.match_syn": (match + syn) / d, "fp.oov": oov / d,
            "fp.n_words": math.log1p(n)}


def fingerprint_features(model, tokenizer, prefix_id, texts, device, batch=32, max_tokens=320):
    """One dict of NAMES per text, from the observer's top-1 predictions (bf16/float32 as the model is loaded)."""
    import torch
    from corpus.attacks import STOP
    out = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else prefix_id
    cache = {}

    def tok_str(i):
        if i not in cache:
            cache[i] = tokenizer.decode([i])
        return cache[i]
    for b0 in range(0, len(order), batch):
        idx = order[b0:b0 + batch]
        encs = [tokenizer(texts[i], add_special_tokens=False, return_offsets_mapping=True) for i in idx]
        seqs = [[prefix_id] + e["input_ids"][:max_tokens] for e in encs]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        with torch.inference_mode():
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            top = logits[:, :-1].argmax(-1).cpu().numpy()  # prediction of token t+1 from positions <= t
        for j, (i, e) in enumerate(zip(idx, encs)):
            k = min(len(e["input_ids"]), max_tokens)
            out[i] = chunk_features(texts[i], e["offset_mapping"][:k], e["input_ids"][:k], top[j, :k], tok_str, STOP)
    return out

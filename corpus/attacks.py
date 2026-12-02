"""Deterministic text attacks of the attack benchmark (decision 009). Each function takes the text and a seeded
random.Random and returns the attacked text. LLM attacks are in scripts/gen_attacks.py.

Character level: homoglyph (10% of Latin letters -> Cyrillic/Greek look-alikes), zerowidth (a zero-width space inside
20% of words), typo3 / typo8 (one random edit in 3% / 8% of words: swap, drop, double or keyboard neighbour).
Word level: synonym15 / synonym30 (WordNet synonym for 15% / 30% of content words, base forms only), articles
(40% of a/an/the deleted). Sentence level: shuffle (sentences shuffled within each paragraph, first kept).
"""
import random
import re

from detector.chunking import sentence_spans

NLTK_DATA = "/data/aidetect/nltk_data"
LOOKALIKE = {"a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у", "i": "і", "s": "ѕ", "j": "ј",
             "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т",
             "X": "Х", "Y": "У"}
KEYBOARD = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
STOP = set("""a an the and or but if then than so of in on at to for from by with without about into over under
between among through during before after above below up down out off again further once here there when where why
how all any both each few more most other some such no nor not only own same too very can will just should now is are
was were be been being have has had having do does did doing i me my we our you your he him his she her it its they
them their what which who whom this that these those am would could might must shall may also as""".split())
_WORD = re.compile(r"[A-Za-z]+")


def _neighbours():
    nb = {}
    for row in KEYBOARD:
        for i, ch in enumerate(row):
            nb[ch] = (row[i - 1] if i else "") + (row[i + 1] if i + 1 < len(row) else "")
    return nb


NEIGHBOURS = _neighbours()


def homoglyph(text, rng, rate=0.10):
    return "".join(LOOKALIKE[c] if c in LOOKALIKE and rng.random() < rate else c for c in text)


def zerowidth(text, rng, rate=0.20):
    def sub(m):
        w = m.group()
        if len(w) < 3 or rng.random() >= rate:
            return w
        k = rng.randrange(1, len(w))
        return w[:k] + "​" + w[k:]
    return _WORD.sub(sub, text)


def _typo_word(w, rng):
    k = rng.randrange(len(w))
    op = rng.choice(("swap", "drop", "double", "neighbour"))
    if op == "swap" and k + 1 < len(w):
        return w[:k] + w[k + 1] + w[k] + w[k + 2:]
    if op == "drop" and len(w) > 3:
        return w[:k] + w[k + 1:]
    if op == "double":
        return w[:k] + w[k] + w[k:]
    nb = NEIGHBOURS.get(w[k].lower(), "")
    if nb:
        c = rng.choice(nb)
        return w[:k] + (c.upper() if w[k].isupper() else c) + w[k + 1:]
    return w[:k] + w[k] + w[k:]


def typo(text, rng, rate):
    return _WORD.sub(lambda m: _typo_word(m.group(), rng) if len(m.group()) >= 3 and rng.random() < rate
                     else m.group(), text)


_WN = None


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


def _synonym(word):
    """The first single-word lemma of the word's synsets (most frequent sense first) that differs from it, if the
    word is a base form (so the replacement keeps its grammar more often)."""
    wn = _wordnet()
    low = word.lower()
    if low in STOP or len(low) < 3:
        return None
    for syn in wn.synsets(low):
        if wn.morphy(low, syn.pos()) != low:
            continue
        for lem in syn.lemma_names():
            if "_" not in lem and lem.lower() != low and lem.isalpha():
                return lem.capitalize() if word[0].isupper() else lem
    return None


def synonym(text, rng, rate):
    words = [m for m in _WORD.finditer(text) if m.group().lower() not in STOP and len(m.group()) >= 3]
    want = int(round(rate * len(words)))
    order = list(range(len(words)))
    rng.shuffle(order)
    repl = {}
    for i in order:
        if len(repl) >= want:
            break
        s = _synonym(words[i].group())
        if s:
            repl[words[i].start()] = (words[i].end(), s)
    out, pos = [], 0
    for start in sorted(repl):
        end, s = repl[start]
        out.append(text[pos:start])
        out.append(s)
        pos = end
    out.append(text[pos:])
    return "".join(out)


def articles(text, rng, rate=0.40):
    t = re.sub(r"\b(?:a|an|the|A|An|The) (?=\w)", lambda m: "" if rng.random() < rate else m.group(), text)
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)  # sentence starts


def shuffle(text, rng):
    paras = re.split(r"(\n\s*\n)", text)
    out = []
    for p in paras:
        if not p.strip() or re.fullmatch(r"\n\s*\n", p):
            out.append(p)
            continue
        sents = [p[s:e] for s, e, _ in sentence_spans(p)]
        if len(sents) > 2:
            rest = sents[1:]
            rng.shuffle(rest)
            sents = [sents[0]] + rest
        out.append(" ".join(sents))
    return "".join(out)


ATTACKS = {
    "homoglyph": homoglyph, "zerowidth": zerowidth,
    "typo3": lambda t, r: typo(t, r, 0.03), "typo8": lambda t, r: typo(t, r, 0.08),
    "synonym15": lambda t, r: synonym(t, r, 0.15), "synonym30": lambda t, r: synonym(t, r, 0.30),
    "articles": articles, "shuffle": shuffle,
}
TRAINABLE = {"homoglyph", "zerowidth", "typo3", "synonym15", "para_qwen4b"}  # decision 009, column T

"""Chunking (REBUILD.md §5.3, FACTS §1.4).

Contiguous chunks of at most `MAX_TOKENS` (256) reader-model tokens. Every chunk is an exact substring of the
normalised text, lies inside one prose block (`ProseView`), and ends at a paragraph boundary where possible,
otherwise at a sentence boundary (a sentence longer than the limit is cut at a word boundary). Training chunks are
cut with this same function.

Tokens are counted with any object that has the Hugging Face tokenizer call signature
(`tok(text, add_special_tokens=False)["input_ids"]`); tests pass a whitespace tokenizer.
"""
import re

from .prose import ProseView

MAX_TOKENS = 256
MIN_CHUNK_TOKENS = 64  # a short last chunk is rebalanced with the one before it

# sentence end: terminal punctuation, optional closing quotes/brackets, then whitespace
_SENT_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)")
_ABBREV = re.compile(r"(\b(mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e|cf|fig|no|vol|pp|al|approx|inc|ltd|co|"
                     r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)|\b[A-Z])\.$", re.IGNORECASE)


def sentence_spans(text, start=0, end=None):
    """[(s, e, ends_paragraph)] of the sentences of text[start:end], as absolute offsets with whitespace trimmed.
    A newline also ends a sentence; ends_paragraph is True before a blank line, at the end, or before a newline
    that follows terminal punctuation."""
    end = len(text) if end is None else end
    cuts = set()
    for m in _SENT_END.finditer(text, start, end):
        if _ABBREV.search(text[max(start, m.end() - 6):m.end()]):
            continue
        cuts.add(m.end())
    for m in re.finditer(r"\n", text[start:end]):
        cuts.add(start + m.start())
    cuts = sorted(c for c in cuts if start < c < end) + [end]
    spans, s = [], start
    for c in cuts:
        a, b = s, c
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            after = text[b:c + 2] if c < end else ""
            nl = text[b:min(end, b + 3)]
            ends_par = (c >= end or "\n\n" in text[b:min(end, c + 2)]
                        or ("\n" in nl and bool(re.search(r"[.!?…:\"'”’)\]]$", text[a:b]))))
            spans.append((a, b, ends_par))
        s = c
    return spans


def _ntok(tok, s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def _split_long(text, a, b, tok, max_tokens):
    """Cut text[a:b] (one over-long sentence) into pieces of at most max_tokens tokens at word boundaries."""
    pieces = []
    while a < b:
        if _ntok(tok, text[a:b]) <= max_tokens:
            pieces.append((a, b, False))
            break
        # binary search the longest prefix (ending at whitespace) within the limit
        ws = [m.start() for m in re.finditer(r"\s+", text[a:b])]
        cands = [a + i for i in ws if i > 0]
        lo, hi, best = 0, len(cands) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            if _ntok(tok, text[a:cands[mid]]) <= max_tokens:
                best, lo = cands[mid], mid + 1
            else:
                hi = mid - 1
        if best is None:  # a single huge "word": cut by characters
            lo, hi, best = a + 1, b, a + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if _ntok(tok, text[a:mid]) <= max_tokens:
                    best, lo = mid, mid + 1
                else:
                    hi = mid - 1
        pieces.append((a, best, False))
        a = best
        while a < b and text[a].isspace():
            a += 1
    return pieces


def _pack(text, units, tok, max_tokens):
    """Greedy packing of sentence units into chunks; a chunk ends at the last paragraph end inside it when that
    keeps at least half the limit, otherwise at the last sentence that fits."""
    chunks, i = [], 0
    while i < len(units):
        j, last_par = i, None
        while j < len(units) and _ntok(tok, text[units[i][0]:units[j][1]]) <= max_tokens:
            if units[j][2]:
                last_par = j
            j += 1
        if j == i:  # cannot happen after _split_long, but never loop forever
            j = i + 1
        elif j < len(units) and last_par is not None and last_par > i - 1:
            if _ntok(tok, text[units[i][0]:units[last_par][1]]) >= max_tokens // 2:
                j = last_par + 1
        chunks.append((i, j))
        i = j
    return chunks


def chunk_spans(text, tok, max_tokens=MAX_TOKENS, view=None):
    """[(start, end)] of the chunks of a normalised text: exact substrings inside prose blocks."""
    view = view or ProseView(text)
    out = []
    for a, b in view.prose_blocks():
        units = []
        for s, e, par in sentence_spans(text, a, b):
            if _ntok(tok, text[s:e]) > max_tokens:
                pieces = _split_long(text, s, e, tok, max_tokens)
                pieces[-1] = (pieces[-1][0], pieces[-1][1], par)
                units.extend(pieces)
            else:
                units.append((s, e, par))
        if not units:
            continue
        groups = _pack(text, units, tok, max_tokens)
        # rebalance a short last chunk with the one before it
        if len(groups) >= 2:
            (i0, j0), (i1, j1) = groups[-2], groups[-1]
            if _ntok(tok, text[units[i1][0]:units[j1 - 1][1]]) < MIN_CHUNK_TOKENS:
                best = None
                for k in range(i0 + 1, j1):
                    left = _ntok(tok, text[units[i0][0]:units[k - 1][1]])
                    right = _ntok(tok, text[units[k][0]:units[j1 - 1][1]])
                    if left <= max_tokens and right <= max_tokens:
                        score = abs(left - right) - (20 if units[k - 1][2] else 0)
                        if best is None or score < best[0]:
                            best = (score, k)
                if best is not None:
                    groups[-2:] = [(i0, best[1]), (best[1], j1)]
        for i, j in groups:
            out.append((units[i][0], units[j - 1][1]))
    return out


def chunk_text(text, tok, max_tokens=MAX_TOKENS, view=None):
    """The chunk strings of a normalised text (see chunk_spans)."""
    return [text[a:b] for a, b in chunk_spans(text, tok, max_tokens, view)]

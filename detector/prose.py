"""Prose filter (REBUILD.md §5.2, FACTS §1.3).

Tables, equation fragments, code, reference-list entries and verbatim repeats of an earlier paragraph are not
scored. Headings and captions count as prose. Below `MIN_PROSE_WORDS` (50) words of prose the detector abstains;
below about 150 words scores are unreliable (`RELIABLE_WORDS`).

`ProseView(text)` splits a normalised text into line segments, each with a kind ("prose", "blank", "table", "code",
"equation", "reference", "repeat"), and groups consecutive prose lines (blank lines included) into prose blocks.
Chunks are cut inside prose blocks only, so a chunk never contains a non-prose line and is still an exact substring
of the text.
"""
import re
from dataclasses import dataclass

MIN_PROSE_WORDS = 50
RELIABLE_WORDS = 150
REPEAT_MIN_WORDS = 5
MIN_BLOCK_WORDS = 10  # a prose block this short between non-prose lines is a fragment, not scored

_ALPHA_WORD = re.compile(r"[^\W\d_]{2,}")
_ANY_WORD = re.compile(r"\w+")
_REF_HEADING = re.compile(r"^\s*(#+\s*)?(references?|bibliography|works cited|literature cited|reference list|"
                          r"sources|citations|works consulted)\s*:?\s*$", re.IGNORECASE)
_CODE_START = re.compile(r"^\s*(def |class |import |from \S+ import |#include|#define|public |private |protected |"
                         r"static |void |int |function |var |let |const |return\b|elif |else:|try:|except\b|"
                         r"print\(|console\.|System\.out|\}|\{\s*$|@\w+\(|//|/\*|\*/|<\?php|<!DOCTYPE|</?[a-z]+[ >])")
_CODE_END = re.compile(r"[;{}]\s*$")
_CODE_SYMBOLS = set("{}[]();=<>_#$\\/*&^%~`|")
_MATH_SYMBOLS = set("=+−×÷^∑∫√≤≥±∞∂∆∇≈≠<>")
_LATEX_CMD = re.compile(r"\\[a-zA-Z]{2,}")
_YEAR = re.compile(r"\((1[6-9]|20)\d\d[a-z]?\)|\b(1[6-9]|20)\d\d[a-z]?\.|, (1[6-9]|20)\d\d\b")
_REF_MARKERS = re.compile(r"(doi[:.]|https?://|www\.|retrieved from|accessed|pp\.|vol\.|journal|press|"
                          r"university|proceedings|\bed(s)?\.|isbn|et al\.)", re.IGNORECASE)
_REF_START = re.compile(r"^\s*(\[\d+\]|\d+\.\s|[A-Z][A-Za-z'\-]+, ([A-Z]\.|[A-Z][a-z]+)( ?[A-Z]\.)*)")
_LIST_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


@dataclass
class Segment:
    start: int
    end: int  # exclusive; the line without its newline
    kind: str


def _alpha_words(s):
    return _ALPHA_WORD.findall(s)


def line_kind(line):
    """Kind of one non-blank line, without context (fences, reference sections and repeats are handled by
    ProseView)."""
    s = line.strip()
    nonspace = [c for c in s if not c.isspace()]
    if not nonspace:
        return "blank"
    aw = _alpha_words(s)
    n_alpha = len(aw)
    # tables
    if s.count("|") >= 2 or s.count("\t") >= 2 or _LIST_TABLE_SEP.match(s):
        return "table"
    digits = sum(c.isdigit() for c in nonspace)
    if digits / len(nonspace) > 0.4 and n_alpha < 6:
        return "table"
    # LaTeX equations (before code: backslashes and braces would read as code)
    if len(_LATEX_CMD.findall(s)) >= 2 or (s.count("$") >= 2 and n_alpha < 12):
        return "equation"
    # code
    sym = sum(c in _CODE_SYMBOLS for c in nonspace)
    if _CODE_START.match(line) and (n_alpha < 12 or sym / len(nonspace) > 0.05):
        return "code"
    if _CODE_END.search(s) and sym / len(nonspace) > 0.08:
        return "code"
    # other equations
    math = sum(c in _MATH_SYMBOLS for c in nonspace)
    if math >= 2 and n_alpha < 4:
        return "equation"
    if math >= 1 and n_alpha <= 1 and len(nonspace) <= 40:
        return "equation"
    if sym / len(nonspace) > 0.15 and n_alpha < 10:
        return "code"
    # reference-list entries
    if _REF_START.match(s) and _YEAR.search(s) and _REF_MARKERS.search(s):
        return "reference"
    if re.match(r"^\s*\[\d+\]", s) and (_YEAR.search(s) or _REF_MARKERS.search(s)):
        return "reference"
    return "prose"


def _para_key(s):
    return " ".join(s.lower().split())


class ProseView:
    """Line segments of a normalised text with their kinds, and the prose blocks between non-prose segments."""

    def __init__(self, text):
        self.text = text
        self.segments = []
        pos, in_fence, in_refs = 0, False, False
        seen = set()
        lines = text.split("\n")
        for line in lines:
            start, end = pos, pos + len(line)
            pos = end + 1
            s = line.strip()
            if s.startswith("```") or s.startswith("~~~"):
                in_fence = not in_fence
                self.segments.append(Segment(start, end, "code"))
                continue
            if in_fence:
                self.segments.append(Segment(start, end, "code" if s else "blank"))
                continue
            if not s:
                self.segments.append(Segment(start, end, "blank"))
                continue
            if _REF_HEADING.match(s):
                in_refs = True
                self.segments.append(Segment(start, end, "reference"))
                continue
            if in_refs:
                self.segments.append(Segment(start, end, "reference"))
                continue
            kind = line_kind(line)
            if kind == "prose":
                key = _para_key(s)
                if len(_ANY_WORD.findall(s)) >= REPEAT_MIN_WORDS:
                    if key in seen:
                        kind = "repeat"
                    seen.add(key)
            self.segments.append(Segment(start, end, kind))

    def _blocks(self):
        """[(start, end, n_words)] of maximal runs of prose lines (blank lines inside a run allowed)."""
        blocks, cur = [], None
        for seg in self.segments:
            if seg.kind == "prose":
                cur = [seg.start, seg.end] if cur is None else [cur[0], seg.end]
            elif seg.kind == "blank":
                continue
            else:
                if cur:
                    blocks.append(tuple(cur))
                cur = None
        if cur:
            blocks.append(tuple(cur))
        return [(a, b, len(_ANY_WORD.findall(self.text[a:b]))) for a, b in blocks]

    def prose_blocks(self):
        """[(start, end)] of the prose blocks that are scored: runs of prose lines with at least MIN_BLOCK_WORDS
        words, or the only block of the text."""
        bl = self._blocks()
        return [(a, b) for a, b, n in bl if n >= MIN_BLOCK_WORDS or len(bl) == 1]

    def prose_words(self):
        """Words in the scored prose blocks (the abstention rule counts these)."""
        return sum(len(_ANY_WORD.findall(self.text[a:b])) for a, b in self.prose_blocks())

    def counts(self):
        """Number of non-blank lines of each kind; prose lines in fragments (short blocks) count as "fragment"."""
        scored = self.prose_blocks()
        out = {}
        for s in self.segments:
            if s.kind == "blank":
                continue
            k = s.kind
            if k == "prose" and not any(a <= s.start and s.end <= b for a, b in scored):
                k = "fragment"
            out[k] = out.get(k, 0) + 1
        return out


def is_prose(text, min_words=MIN_PROSE_WORDS):
    """True when the (normalised) text has at least `min_words` words of prose."""
    return ProseView(text).prose_words() >= min_words

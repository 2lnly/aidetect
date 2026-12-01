"""Text normalisation, applied before anything else (REBUILD.md §5.1, FACTS §1.2).

- HTML line and paragraph breaks (`<br>`, `<p>`, `</p>`) become newlines and `&nbsp;` a space.
- Evasion characters are removed or replaced and **counted as evasion attempts**:
  - zero-width characters (ZWSP, ZWNJ, word joiner, Mongolian vowel separator, and ZWJ) *between two letters*;
  - odd spaces (en/em/thin/hair/ideographic spaces and the like) become a plain space. A no-break space (U+00A0)
    and a narrow no-break space (U+202F) are common in genuine text, so they are replaced but not counted;
  - Cyrillic/Greek look-alike letters inside a word that also has Latin letters become their Latin twin.
- Left alone: genuine Greek symbols and Cyrillic words (no Latin letter in the word), emoji joiners (ZWJ between
  non-letters), byte-order marks and soft hyphens.
- NFKC, then line ends become `\\n`, trailing spaces on a line are dropped and runs of 3+ newlines become 2.

`normalize` is idempotent: normalize(normalize(t)[0])[0] == normalize(t)[0].
"""
import re
import unicodedata

ZERO_WIDTH = "​‌‍⁠᠎"
# odd spaces counted as evasion (NBSP U+00A0 and narrow NBSP U+202F are replaced silently)
ODD_SPACES = "            　 "
QUIET_SPACES = "  "

# Cyrillic and Greek letters that look like Latin ones
HOMOGLYPHS = {
    # Cyrillic lower case
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "ԁ": "d", "һ": "h", "ӏ": "l", "ԛ": "q", "ԝ": "w", "ɡ": "g",
    # Cyrillic upper case
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "Х": "X", "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S", "Ԁ": "D", "Һ": "H", "Ԛ": "Q", "Ԝ": "W",
    # Greek lower case
    "ο": "o", "α": "a", "ν": "v", "ρ": "p", "ι": "i", "κ": "k", "υ": "u", "τ": "t",
    # Greek upper case
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
}
_HG = "".join(HOMOGLYPHS)
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)  # runs of letters
_LATIN_RE = re.compile(r"[A-Za-z]")
_ZW_IN_WORD_RE = re.compile(r"(?<=[^\W\d_])[" + ZERO_WIDTH + r"]+(?=[^\W\d_])")
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_P_RE = re.compile(r"</?p(\s[^>]*)?>", re.IGNORECASE)
_NBSP_RE = re.compile(r"&nbsp;|&#160;|&#xa0;", re.IGNORECASE)


def _fix_homoglyph_word(m, counter):
    w = m.group(0)
    if not _LATIN_RE.search(w) or not any(c in HOMOGLYPHS for c in w):
        return w
    counter[0] += sum(c in HOMOGLYPHS for c in w)
    return "".join(HOMOGLYPHS.get(c, c) for c in w)


def normalize(text):
    """Return (normalised text, flags). flags: counts of each evasion kind and `evasion_suspected`."""
    if text is None:
        text = ""
    t = str(text)
    # odd spaces (counted on the raw text: NFKC would turn most of them into plain spaces)
    n_sp = sum(t.count(c) for c in ODD_SPACES)
    for c in ODD_SPACES + QUIET_SPACES:
        if c in t:
            t = t.replace(c, " ")
    # zero-width characters between letters
    n_zw = sum(len(m.group(0)) for m in _ZW_IN_WORD_RE.finditer(t))
    t = _ZW_IN_WORD_RE.sub("", t)
    # look-alike letters inside words that also contain Latin letters
    cnt = [0]
    if any(c in t for c in _HG):
        t = _WORD_RE.sub(lambda m: _fix_homoglyph_word(m, cnt), t)
    n_hg = cnt[0]
    t = unicodedata.normalize("NFKC", t)
    # HTML breaks (after NFKC, which can turn full-width brackets into "<br>")
    t = _HTML_BR_RE.sub("\n", t)
    t = _HTML_P_RE.sub("\n\n", t)
    t = _NBSP_RE.sub(" ", t)
    # line ends and blank-line runs
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n\n")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = t.strip()
    flags = {"zero_width_in_words": n_zw, "odd_spaces": n_sp, "lookalike_letters": n_hg}
    flags["evasion_suspected"] = bool(n_zw or n_hg or n_sp >= 3)
    return t, flags

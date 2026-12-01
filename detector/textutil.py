"""Small text helpers shared by the package and the scripts (scripts cannot import each other under `python -I`).

- `h`: the corpus builder's stable text hash (crc32 of UTF-8), used for hash splits and seeded choices.
- `shingles`: lower-cased `\\w+` tokens in 8-word windows, hashed with crc32 (FACTS §2.6).
- `Index`: shingle index over a set of rows, with "hits" at >= `min_shared` shared shingles.
- `sha256`: hex digest of a text, for score caches and committed records of embedded human text.
"""
import hashlib
import re
import zlib
from collections import defaultdict

WORD_RE = re.compile(r"\w+")


def h(s):
    """Stable 32-bit hash of a string (crc32 of its UTF-8 bytes)."""
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


def sha256(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def words(text):
    return WORD_RE.findall(text.lower())


def shingles(text, n=8):
    """Set of crc32 hashes of the n-word windows of lower-cased \\w+ tokens (empty for texts under n words)."""
    w = words(text)
    return {zlib.crc32(" ".join(w[i:i + n]).encode("utf-8")) for i in range(len(w) - n + 1)}


class Index:
    """Shingle index over rows: `hits(text)` lists the indexed keys sharing at least `min_shared` shingles."""

    def __init__(self, min_shared=5, n=8):
        self.min_shared, self.n = min_shared, n
        self.post = defaultdict(set)
        self.size = {}

    def add(self, key, text):
        sh = shingles(text, self.n)
        self.size[key] = len(sh)
        for s in sh:
            self.post[s].add(key)

    def shared(self, text):
        """{key: number of shared shingles} for every indexed key sharing at least one."""
        out = defaultdict(int)
        for s in shingles(text, self.n):
            for k in self.post.get(s, ()):
                out[k] += 1
        return dict(out)

    def hits(self, text, min_shared=None):
        m = self.min_shared if min_shared is None else min_shared
        return {k: c for k, c in self.shared(text).items() if c >= m}

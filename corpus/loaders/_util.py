"""Helpers for loaders: the doc() constructor (validates fields) and safe readers for data files."""
import csv
import gzip
import io
import json
import os
import sqlite3
import sys
import zipfile

LABELS = {0: "human", 1: "AI", -1: "mixed (human text edited, polished, continued or partly written by AI)"}
DOMAINS = {"essay", "student_writing", "academic", "abstract", "news", "wiki", "story", "creative", "qa", "review",
           "social", "web", "email", "speech", "script", "poetry", "legal", "medical", "science", "code_comment",
           "dialogue", "letter", "report", "other"}
VARIANTS = {"plain", "paraphrased", "humanized", "polished", "rewritten", "continued", "edited", "translated",
            "attack", "prompted_style", "mixed_spans", "summarized", "other"}

csv.field_size_limit(sys.maxsize)


def doc(doc_id, text, label, generator, domain, subset="", group=None, variant="plain", lang="en", **meta):
    """One document. doc_id: stable and unique within the source; label: 0 human, 1 AI, -1 mixed; generator:
    "human" for label 0, else the model name as the dataset gives it (or "unknown"); domain: one of DOMAINS;
    subset: the dataset's own file/subset name; group: the unit that must stay in one split (e.g. the human source
    text or prompt an AI text was generated from), or None; variant: one of VARIANTS (AI text that was modified
    after generation, or the kind of mixing); lang: ISO code; meta: anything else (JSON-serialisable)."""
    if label not in LABELS:
        raise ValueError(f"bad label {label!r}")
    if not isinstance(text, str):
        raise TypeError(f"text of {doc_id} is {type(text)}")
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r} (use one of {sorted(DOMAINS)})")
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r} (use one of {sorted(VARIANTS)})")
    if label == 0 and generator != "human":
        raise ValueError(f"human doc {doc_id} has generator {generator!r}")
    if label != 0 and generator == "human":
        raise ValueError(f"AI/mixed doc {doc_id} has generator 'human'")
    return {"doc_id": str(doc_id), "text": text, "label": label, "generator": str(generator), "domain": domain,
            "subset": str(subset), "group": None if group is None else str(group), "variant": variant,
            "lang": lang, "meta": meta}


def open_text(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    if path.endswith(".zst"):
        from backports import zstd
        return io.TextIOWrapper(zstd.open(path, "rb"), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def read_json(path):
    with open_text(path) as fh:
        return json.load(fh)


def read_jsonl(path):
    with open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_csv(path, delimiter=",", **kw):
    with open_text(path) as fh:
        yield from csv.DictReader(fh, delimiter=delimiter, **kw)


def read_parquet(path, columns=None):
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=columns).to_pylist()


def read_xlsx(path, sheet=None):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    rows = ws.iter_rows(values_only=True)
    head = [str(c) for c in next(rows)]
    for r in rows:
        yield dict(zip(head, r))


def read_sqlite(path, query):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        for r in con.execute(query):
            yield dict(r)
    finally:
        con.close()


def zip_members(path, pwd=None):
    """[(name, bytes)] of the files in a zip archive (read in memory, never extracted to disk)."""
    with zipfile.ZipFile(path) as z:
        return [(n, z.read(n, pwd=pwd.encode() if isinstance(pwd, str) else pwd)) for n in sorted(z.namelist())
                if not n.endswith("/")]


def files(root, exts):
    """Sorted data files under root with one of the extensions, skipping .git."""
    out = []
    for d, ds, fs in os.walk(root):
        ds[:] = sorted(x for x in ds if x != ".git")
        out += [os.path.join(d, f) for f in sorted(fs) if f.lower().endswith(tuple(exts))]
    return out

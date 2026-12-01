"""ASAP-AES (Hewlett Foundation Automated Essay Scoring, Kaggle 2012), GitHub copy alex-karev/ASAP: 12,978 human essays
by US students in grades 7-10, essay sets 1-8. Anonymised entities are kept as tags (@PERSON1, @CAPS1, @LOCATION2...).

Read from original/ASAP.tsv (the Kaggle training_set_rel3.tsv), not ASAP.parquet: the parquet decoded the TSV as
latin1 (cp1252 smart quotes became C1 control characters, 3,357 essays) and its pandas read merged essays 10534-10536
into one row (an unbalanced leading quote), leaving 12,976 rows. The TSV mixes encodings per line: 9,383 essays are
ASCII, 3,564 cp1252 (bytes 0x91-0x94, 0x85, 0x96...) and 31 UTF-8; each essay is decoded as UTF-8 when valid, else
cp1252 (meta["encoding"]). Fields are split on tabs (every line has 28); an essay wrapped in double quotes is unwrapped
and its doubled quotes ("") undone, except in the 54 wrapped essays whose inner quotes are single (malformed CSV
quoting), which keep them as they are. Grade levels come from descriptions/essay_set_descriptions.xlsx.
"""
import os
import re

from ._util import doc, read_xlsx

SOURCE = "ASAP"

GRADE = {1: 8, 2: 10, 3: 10, 4: 10, 5: 8, 6: 10, 7: 7, 8: 10}  # fallback if the xlsx cannot be read
GENRE = {1: "argument", 2: "argument", 3: "source-dependent", 4: "source-dependent", 5: "source-dependent",
         6: "source-dependent", 7: "narrative", 8: "narrative"}


def _decode(b):
    if all(c < 0x80 for c in b):
        return b.decode("ascii"), "ascii"
    try:
        return b.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return b.decode("cp1252", errors="replace"), "cp1252"


def _unquote(b):
    if len(b) >= 2 and b.startswith(b'"') and b.endswith(b'"'):
        inner = b[1:-1]
        if all(len(m.group()) % 2 == 0 for m in re.finditer(rb'"+', inner)):
            return inner.replace(b'""', b'"')
        return inner
    return b


def _num(b):
    s = b.decode("ascii", errors="replace").strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def load(path):
    grade = dict(GRADE)
    try:
        for r in read_xlsx(os.path.join(path, "descriptions", "essay_set_descriptions.xlsx")):
            if r.get("essay_set") is not None and r.get("grade_level") is not None:
                grade[int(r["essay_set"])] = int(r["grade_level"])
    except Exception:  # noqa: BLE001 - the xlsx only supplies grade levels
        pass
    with open(os.path.join(path, "original", "ASAP.tsv"), "rb") as fh:
        lines = fh.read().split(b"\n")
    head = [h.decode("ascii") for h in lines[0].rstrip(b"\r").split(b"\t")]
    if head[:3] != ["essay_id", "essay_set", "essay"]:
        raise ValueError(f"unexpected ASAP.tsv header {head[:3]}")
    for line in lines[1:]:
        line = line.rstrip(b"\r")
        if not line.strip():
            continue
        f = line.split(b"\t")
        if len(f) != len(head):
            raise ValueError(f"ASAP.tsv line with {len(f)} fields: {line[:40]!r}")
        essay_id, essay_set = f[0].decode("ascii").strip(), int(f[1])
        text, enc = _decode(_unquote(f[2]))
        scores = {h: _num(v) for h, v in zip(head[3:], f[3:])}
        meta = {"essay_set": essay_set, "essay_id": essay_id, "grade": grade.get(essay_set),
                "genre": GENRE.get(essay_set), "encoding": enc}
        meta.update({k: v for k, v in scores.items() if v is not None and ("domain" in k)})
        yield doc(f"set{essay_set}:{essay_id}", text, 0, "human", "essay", subset=f"set{essay_set}", **meta)

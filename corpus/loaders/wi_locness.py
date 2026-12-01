"""Write & Improve + LOCNESS v2.1 (BEA-2019 shared task; University of Cambridge / UCLouvain CECL), evaluation only
(decision 008). Non-commercial research and educational use; no redistribution; never committed.

wi+locness/json/{A,B,C}.{train,dev}.json: Write & Improve submissions by learners of English (letters, stories,
articles, essays; 2014-2019), one JSON object per line with text, id, cefr and userid; N.dev.json: 50 essays by native
English students from LOCNESS. The test texts (test/ABCN.test.bea19.orig) have no ids or levels and are not read.
"""
import glob
import json
import os

from ._util import doc

SOURCE = "wi_locness"


def load(path):
    for f in sorted(glob.glob(os.path.join(path, "wi+locness", "json", "*.json"))):
        level, split = os.path.basename(f).split(".")[:2]
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                native = level == "N"
                yield doc(r["id"], r["text"], 0, "human", "essay" if native else "student_writing",
                          subset=f"{level}.{split}", group=None if native else r.get("userid"), lang="en",
                          cefr=r.get("cefr"), level=level, split=split, userid=r.get("userid"),
                          corpus="LOCNESS" if native else "Write & Improve")

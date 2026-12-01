"""Herbold et al., "A large-scale comparison of human-written versus ChatGPT-generated essays"
(sherbold/chatgpt-student-essay-study): data/essays-without-markers.csv (';'-separated) has 90 rows, one per
essayforum topic, with the student essay and the ChatGPT (GPT-3.5, column "ChatGPT-3") and ChatGPT (GPT-4) essays on
the same topic. The other essay CSVs repeat the same texts with linguistic features/ratings; ratings.csv holds scores
only. group = the topic row, so a student essay and its two AI counterparts stay together.

Every GPT-4 essay opens with a "Title: ..." line (once with the leading "T" missing); that generation artefact is moved
to meta.title so that it cannot act as a label shortcut.
"""
import re

from ._util import doc, read_csv

SOURCE = "chatgpt-student-essay-study"

COLUMNS = (("Student", 0, "human"), ("ChatGPT-3", 1, "chatgpt-3.5"), ("ChatGPT-4", 1, "chatgpt-4"))
TITLE = re.compile(r"\A\s*T?itle:[ \t]*([^\n]*)\n+")


def load(path):
    for r in read_csv(f"{path}/data/essays-without-markers.csv", delimiter=";"):
        rid, fname, topic = r["id"].strip(), r["File"].strip(), r["Topic"].strip()
        for col, label, generator in COLUMNS:
            text = r[col]
            meta = {"file": fname, "topic": topic, "column": col}
            m = TITLE.match(text)
            if label == 1 and m:
                meta["title"] = m.group(1).strip()
                text = text[m.end():]
            yield doc(f"{fname}:{col}", text.strip(), label, generator, "student_writing", subset=col,
                      group=f"topic{rid}", **meta)

"""Chen et al. 2026, "Stylometric detection of AI-generated texts" (rongzhichen/stylometric-ai-detection):
data/gpt_essays/<topic>/<topic> - <n>.txt are 2,173 GPT-4o-mini essays ("write a 1000-word essay on this subject"),
one per title of an Aeon essay. The human Aeon essays are not redistributed (copyright); data/function_words/ holds
only 71-dim count vectors for both sides, so no human text is yielded. data/titles.csv maps topic/file to the Aeon title
(kept in meta). group = topic/file, i.e. the Aeon essay the AI essay was written from, so a later-added human copy
(saved as <topic>/<topic> - <n>.txt per data/README.md) can share it.
"""
import os

from ._util import doc, files, read_csv

SOURCE = "stylometric-ai-detection"


def load(path):
    root = os.path.join(path, "data", "gpt_essays")
    titles = {(r["topic"], r["file"]): r["title"] for r in read_csv(os.path.join(path, "data", "titles.csv"))}
    for f in files(root, (".txt",)):
        topic = os.path.basename(os.path.dirname(f))
        name = os.path.basename(f)
        with open(f, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        key = f"{topic}/{name}"
        yield doc(key, text.strip(), 1, "gpt-4o-mini", "essay", subset="gpt_essays", group=key,
                  topic=topic, title=titles.get((topic, name), ""))

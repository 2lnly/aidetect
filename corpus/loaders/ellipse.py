"""ELLIPSE corpus (Crossley et al. 2023), github.com/scrosseye/ELLIPSE-Corpus: ~6,500 essays by English-language
learners in US grades 8-12, all human, scored for proficiency. ELLIPSE_Final_github_train.csv (3,911) plus
ELLIPSE_Final_github_test.zip (2,571; password-protected, password from the repo README, read in memory).
Not read: ellipsis_raw_rater_scores_anon_all_essay.zip (all ~8,900 rated essays with per-rater scores, including
~2,400 essays left out of the final corpus as unreliably rated) and ELL_Rubrics.docx.
"""
import csv
import io
import os

from ._util import doc, read_csv, zip_members

SOURCE = "ELLIPSE-Corpus"

TEST_ZIP_PASSWORD = "ellipse_test"  # given in the repo README
SCORES = ("Overall", "Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions")


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _docs(rows, subset):
    seen = set()
    for i, r in enumerate(rows):
        tid = r["text_id_kaggle"]
        did = f"{subset}:{tid}" if tid and f"{subset}:{tid}" not in seen else f"{subset}:row{i}"
        seen.add(did)
        meta = {"text_id_kaggle": tid, "prompt": r["prompt"], "task": r["task"], "set": r["set"]}
        try:
            meta["grade"] = int(r["grade"])
        except (TypeError, ValueError):
            meta["grade"] = r["grade"]
        meta.update({k.lower(): _float(r[k]) for k in SCORES})
        yield doc(did, r["full_text"], 0, "human", "essay", subset=subset, **meta)


def load(path):
    yield from _docs(read_csv(os.path.join(path, "ELLIPSE_Final_github_train.csv")), "train")
    for name, data in zip_members(os.path.join(path, "ELLIPSE_Final_github_test.zip"), pwd=TEST_ZIP_PASSWORD):
        if name.lower().endswith(".csv"):
            yield from _docs(csv.DictReader(io.StringIO(data.decode("utf-8", errors="replace"))), "test")

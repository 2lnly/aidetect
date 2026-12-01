"""Cambridge Learner Corpus FCE v2.1 (BEA-2019 release; University of Cambridge), evaluation only (decision 008).
Non-commercial research and educational use; never committed.

fce/json/fce.{train,dev,test}.json: First Certificate in English exam answers (2000-2001), one JSON object per line
with text, id ("TR1*0102*2000*01": the candidate's exam script, shared by both answers), q (question number), age,
l1 and scores. doc_id = "<id>:q<q>" (the id alone is not unique); group = the script id, so a candidate's two answers
stay together.
"""
import json
import os

from ._util import doc

SOURCE = "fce"


def load(path):
    for split in ("train", "dev", "test"):
        with open(os.path.join(path, "fce", "json", f"fce.{split}.json"), encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                script = r["id"]
                yield doc(f"{script}:q{r.get('q')}", r["text"], 0, "human", "student_writing", subset=split,
                          group=script, lang="en",
                          question=r.get("q"), age=r.get("age"), l1=r.get("l1"), answer_score=r.get("answer-s"),
                          script_score=r.get("script-s"), year=script.split("*")[2])

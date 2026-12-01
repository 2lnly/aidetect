"""ArguGPT (huhailinguist/ArguGPT): argumentative essays written by GPT models for WECCL / TOEFL11 / GRE writing prompts
(data/argugpt/machine-{train,dev,test}.csv, 7 GPT models) plus an out-of-distribution set (machine-ood.csv: ChatGPT,
gpt4, claude-instant, bloomz-7b, flan-t5-11b on CLEC prompts). The human essays are NOT released (copyright): the
human-*.csv files only list file names and score info, so no human documents are yielded.

gpt2-xl was fed the prompt plus one sentence taken from a human essay and asked to continue, so the first sentence of
every gpt2-xl essay is human-written: those are yielded as mixed (-1, variant "continued").
group = the writing prompt (several GRE prompt ids share one prompt text; they get one group).
"""
import re

from ._util import doc, read_csv

SOURCE = "ArguGPT"
SPLITS = ("train", "dev", "test", "ood")


def _norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def load(path):
    rows = []
    for split in SPLITS:
        for r in read_csv(f"{path}/data/argugpt/machine-{split}.csv"):
            rows.append((split, r))
    first_pid = {}
    for _, r in rows:
        k = _norm(r["prompt"])
        first_pid[k] = min(first_pid.get(k, r["prompt_id"]), r["prompt_id"])
    for split, r in rows:
        model = r["model"].strip()
        meta = {"prompt_id": r["prompt_id"], "prompt": r["prompt"].strip(), "model": model}
        for k in ("temperature", "exam_type", "score", "score_level"):
            if r.get(k) not in (None, ""):
                meta[k] = r[k]
        if model == "gpt2-xl":
            label, variant = -1, "continued"
        else:
            label, variant = 1, "plain"
        domain = "student_writing"
        yield doc(r["id"], r["text"], label, model, domain, subset=split, group=first_pid[_norm(r["prompt"])],
                  variant=variant, **meta)

"""CheckGPT v1 / GPABenchmark (Liu et al., "Check Me If You Can", CCS 2024): https://github.com/liuzey/CheckGPT.

GPABenchmark/{CS,PHX,HSS}_TASK{1,2,3}/{gpt,hum}.json: dicts {paper id: text} (arXiv ids for CS/PHX, SSRN ids for
HSS), gpt and hum aligned by key, 50,000 pairs per file (900k texts in all). Tasks (CheckGPT paper):
  TASK1 GPT-WRI: ChatGPT writes the abstract from the title -> label 1; hum = the full human abstract.
  TASK2 GPT-CPL: ChatGPT completes an abstract given its first part; gpt.json holds only the generated
         completion (label 1, meta continuation_of_prefix, prompt_removed) and hum.json the human second part
         (a suffix of the human abstract, label 0, meta part="second_part").
  TASK3 GPT-POL: ChatGPT polishes the human abstract -> label -1, variant "polished"; hum = the human abstract.
The human abstracts of TASK1 and TASK3 largely coincide (yielded in both; the builder deduplicates by text).
group = f"{subject}:{paper id}" (shared across tasks). generator "chatgpt" as the paper names it.
Not in this repo: GPABench2 (2.38M samples, CheckGPT-v2 / Zenodo record 11215222); Pretrained/*.pth are model
weights (never read).
lang: a cheap stopword guess tags the few hundred non-English (mostly HSS: Spanish, German, ...) abstracts.
"""
import json
import os

from corpus.loaders._util import doc

SOURCE = "CheckGPT"

SUBJECTS = {"CS": "computer science", "PHX": "physics", "HSS": "humanities and social sciences"}
STOP = {
    "en": set("the of and to in is that for on with as by this are be from it an which".split()),
    "es": set("el la de que y en los las del se por con una para es al como su".split()),
    "de": set("der die das und ist nicht zu den von mit sich des auf für im dem ein eine".split()),
    "fr": set("le la les des et est que du dans une pour sur au par pas qui ce".split()),
    "it": set("il di che la per un una del della non sono le gli nel alla ed".split()),
    "pt": set("o os de que e do da em um uma para com não dos das se ao".split()),
}
TASK = {1: "GPT-WRI (written from title)", 2: "GPT-CPL (completion of first part)", 3: "GPT-POL (polished)"}


def _lang(t):
    """Cheap stopword-based tag for the few non-English (mostly HSS) abstracts; 'en' when unsure."""
    words = t[:2000].lower().split()
    en = sum(w in STOP["en"] for w in words)
    if en >= 0.08 * len(words):
        return "en"
    letters = [c for c in t[:2000] if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.5:
        return "und"
    score = {k: sum(w in v for w in words) for k, v in STOP.items()}
    best = max(score, key=score.get)
    if best != "en" and score[best] >= 3 and score[best] > 1.5 * score["en"]:
        return best
    return "en"


def load(path):
    for subj in sorted(SUBJECTS):
        for task in (1, 2, 3):
            folder = f"GPABenchmark/{subj}_TASK{task}"
            subset = f"{subj}_TASK{task}"
            for which in ("hum", "gpt"):
                rel = f"{folder}/{which}.json"
                fp = os.path.join(path, rel)
                if not os.path.exists(fp):
                    continue
                with open(fp, encoding="utf-8") as fh:
                    data = json.load(fh)
                for key, t in data.items():
                    if not isinstance(t, str) or not t.strip():
                        continue
                    meta = {"paper_id": key, "subject": SUBJECTS[subj], "task": TASK[task]}
                    gid = f"{subj}:{key}"
                    lang = _lang(t)
                    if which == "hum":
                        if task == 2:
                            meta["part"] = "second_part"
                        yield doc(f"{rel}:{key}", t, 0, "human", "abstract", subset=subset, group=gid, lang=lang,
                                  **meta)
                    elif task == 3:
                        yield doc(f"{rel}:{key}", t, -1, "chatgpt", "abstract", subset=subset, group=gid,
                                  variant="polished", lang=lang, **meta)
                    else:
                        if task == 2:
                            meta.update(continuation_of_prefix=True, prompt_removed=True)
                        yield doc(f"{rel}:{key}", t, 1, "chatgpt", "abstract", subset=subset, group=gid,
                                  lang=lang, **meta)
                del data

"""Generated documents: loading the Claude batches and turning a stored reply into a document (decision 004).

`document_text(raw, rid)` drops a short assistant opener and a closing offer of more help, then fills known
placeholders ("[Your Name]", "[Date]", ...) with `corpus.essays.fill_placeholders` (seed h(id)); it returns the text
and what was done. `load_generated()` yields every stored document of data/raw/claude_gen/ with its batch's split
role from SPLITS.json.
"""
import glob
import json
import os
import re

from corpus.essays import fill_placeholders
from detector.textutil import h

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "data", "raw", "claude_gen")
_OPENER = re.compile(r"^(here'?s\b|here is\b|here are\b|sure[,!. ]|certainly[,!. ]|of course[,!. ]|absolutely[,!. ]|"
                     r"below (is|are)\b|happy to\b|no problem\b|great question\b|good question\b|"
                     r"i'?ve (written|put|kept|drafted|made|included|tried|used|added)\b|"
                     r"i have (written|put|kept|drafted|made|included)\b|(a )?(quick )?note\b)", re.IGNORECASE)
_CLOSER = re.compile(r"^(let me know|if you'?d like|if you want|if you need|want me to|i can also|feel free|"
                     r"would you like|hope this helps|happy to|good luck|i hope this|do you want|should i |"
                     r"(a |one |quick |a quick |a few |some )?(notes?|tips?|things to)( on| about| for)?\b[^.]{0,40}:|"
                     r"(before you (submit|hand))|replace the |fill in the |i('ve| have) (assumed|invented|made up|"
                     r"kept|used|reworded|written)|i assumed |word count:)", re.IGNORECASE)
_RULE = re.compile(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$")


def _paragraphs(text):
    return [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def document_text(raw, rid):
    pars = _paragraphs(raw)
    steps = []
    if len(pars) > 1:
        first = pars[0].strip()
        if len(first.split()) <= 40 and (first.endswith(":") or _OPENER.match(first)):
            pars = pars[1:]
            steps.append("opener")
            if pars and _RULE.match(pars[0]):
                pars = pars[1:]
    for _ in range(3):  # up to three trailing wrapper paragraphs (notes, offers)
        if len(pars) <= 1:
            break
        last = pars[-1].strip().strip("*_ ")
        if not (len(last.split()) <= 50 and _CLOSER.match(last)):
            break
        pars = pars[:-1]
        steps.append("closing_offer")
        if pars and _RULE.match(pars[-1]):
            pars = pars[:-1]
    text = "\n\n".join(pars)
    text, n = fill_placeholders(text, h(rid))
    if n:
        steps.append(f"placeholders:{n}")
    return text, steps


def splits():
    return json.load(open(os.path.join(GEN, "SPLITS.json")))


def batch_role(batch, sp=None):
    """"heldout", "seeded" (test, in-distribution), "eval" (evaluation only), "mixed" or "train"."""
    sp = sp or splits()
    if batch in sp.get("evaluation_only", []) and batch not in sp.get("heldout_batches", []):
        return "eval"
    if batch in sp.get("heldout_batches", []):
        return "heldout"
    if batch in sp.get("seeded_from_train", []):
        return "seeded"
    if batch in sp.get("mixed_private", []):
        return "mixed"
    if batch.startswith("redteam_"):
        strat = batch.split("_", 2)[-1]
        if strat in sp.get("redteam", {}).get("heldout_strategies", []):
            return "heldout"
    return "train"


def load_generated(batches=None):
    """Every stored document (data/raw/claude_gen/<batch>/NNN.json), in batch and task order."""
    sp = splits()
    for d in sorted(glob.glob(os.path.join(GEN, "*", ""))):
        batch = os.path.basename(os.path.dirname(d))
        if batches is not None and batch not in batches:
            continue
        for p in sorted(glob.glob(os.path.join(d, "[0-9][0-9][0-9].json"))):
            doc = json.load(open(p, encoding="utf-8"))
            doc["role"] = doc.get("role") or batch_role(batch, sp)
            yield doc

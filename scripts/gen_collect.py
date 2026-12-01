"""Turn a writer agent's staging files into one JSON document per task (decision 004 "Storage").

  .venv/bin/python -I scripts/gen_collect.py BATCH [BATCH ...]       (private batches, e.g. polish_*: --private)

For each task with data/raw/claude_gen/<batch>/staging/<task>.txt: writes <task>.json with the text, the exact model
id the writer reported (staging/_model_*.txt), the alias, prompt, genre, style, batch and date, then removes the
staging file. A document whose reported model is not of the alias's family is moved to
data/raw/private_gen/rejected/<batch>/ with the reason. Prints the tasks still missing.
"""
import datetime
import glob
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "data", "raw", "claude_gen")
REJ = os.path.join(ROOT, "data", "raw", "private_gen", "rejected")
PRIV = os.path.join(ROOT, "data", "raw", "private_gen")
INPUTS = os.path.join(ROOT, "data", "raw", "claude_gen_inputs")
COPY_SHINGLES = 25  # decision 004: a generation sharing >= 25 shingles with an embedded human text is not committed
FAMILY = {"opus": "claude-opus", "sonnet": "claude-sonnet", "haiku": "claude-haiku", "fable": "claude-fable"}


def embedded_inputs(batch):
    """{task: embedded text} of a seeded batch, from its private full-prompt task file."""
    p = os.path.join(INPUTS, batch, "_tasks.jsonl")
    if not os.path.exists(p):
        return {}
    out = {}
    for line in open(p, encoding="utf-8"):
        t = json.loads(line)
        if t.get("inputs"):
            full, tmpl = t["prompt"], t["prompt"]
            out[t["task"]] = full
    return out


def collect(batch, private=False):
    from detector.textutil import shingles
    d = os.path.join(PRIV if private else GEN, batch)
    embedded = embedded_inputs(batch)
    st = os.path.join(d, "staging")
    tasks = [json.loads(l) for l in open(os.path.join(d, "_tasks.jsonl"), encoding="utf-8")]
    models = {}
    for p in glob.glob(os.path.join(st, "_model_*.txt")):
        models[os.path.basename(p)[7:-4]] = open(p, encoding="utf-8").read().strip()
    firsts = sorted(models)
    done = missing = rejected = 0
    for t in tasks:
        out = os.path.join(d, f"{t['task']}.json")
        src = os.path.join(st, f"{t['task']}.txt")
        if os.path.exists(out):
            done += 1
            continue
        if not os.path.exists(src):
            missing += 1
            continue
        # the model file of the agent that wrote this task: the last first-task id <= this task
        key = max([f for f in firsts if f <= t["task"]], default=None)
        model = models.get(key, "")
        text = open(src, encoding="utf-8").read().strip()
        doc = {"id": f"claude_gen:{batch}:{t['task']}", "batch": batch, "task": t["task"], "text": text,
               "model": model, "alias": t["alias"], "prompt": t.get("prompt"), "inputs": t.get("inputs"),
               "genre": t.get("genre"), "style": t.get("style"), "role": t.get("role"),
               "date": datetime.date.today().isoformat(),
               "n_words": len(text.split())}
        bad = None
        if not model.startswith(FAMILY[t["alias"]]):
            bad = f"reported model {model!r} is not {FAMILY[t['alias']]}"
        elif len(text.split()) < 30:
            bad = "under 30 words"
        elif not private and t["task"] in embedded and t.get("inputs") and any(
                i.get("split") or i.get("id") for i in t["inputs"]):
            k = len(shingles(text) & shingles(embedded[t["task"]]))
            if k >= COPY_SHINGLES and t.get("genre") != "paraphrase":
                bad = f"shares {k} 8-word shingles with the embedded human text (kept private)"
        if bad:
            os.makedirs(os.path.join(REJ, batch), exist_ok=True)
            json.dump({**doc, "rejected": bad}, open(os.path.join(REJ, batch, f"{t['task']}.json"), "w"), indent=1)
            os.remove(src)
            rejected += 1
            continue
        with open(out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
        os.replace(out + ".tmp", out)
        os.remove(src)
        done += 1
    left = [t["task"] for t in tasks if not os.path.exists(os.path.join(d, f"{t['task']}.json"))]
    if not left and os.path.isdir(st):
        shutil.rmtree(st)
    print(f"{batch}: {done} documents, {rejected} rejected, {len(left)} missing {left[:12]}{'...' if len(left) > 12 else ''}"
          f"; models {sorted(set(models.values()))}")


if __name__ == "__main__":
    args = sys.argv[1:]
    priv = "--private" in args
    for b in [a for a in args if a != "--private"]:
        collect(b, private=priv)

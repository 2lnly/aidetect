"""Task lists of the batches whose prompts embed other text (decision 004): the paraphrase batch, the polished mixed
class and the red-team batches.

- Committed: data/raw/claude_gen/<batch>/_tasks.jsonl with the prompt template ("{input}" where text is embedded)
  and `inputs` = [{"id", "sha256"}] of the embedded rows. Private batches (polish_*) are recorded under
  data/raw/private_gen/<batch>/ instead.
- Not committed: data/raw/claude_gen_inputs/<batch>/_tasks.jsonl with the full prompts the writer reads.

  .venv/bin/python -I scripts/gen_seeded_tasks.py --part paraphrase|polish|redteam
"""
import argparse
import json
import os
import random

from corpus import loaders
from corpus.build import read_jsonl
from corpus.corpora import path
from corpus.essays import fill_placeholders
from corpus.evalsets import ids_path
from detector.textutil import h, sha256

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
MODELS = ("opus", "sonnet", "haiku", "fable")
STRATEGIES = {
    "burstiness": "Vary sentence length a lot: mix very short sentences and fragments with long, winding ones, the "
                  "way people really write. Avoid an even rhythm.",
    "esl_persona": "Write it as a student whose first language is not English (Spanish, Mandarin, Arabic or "
                   "Vietnamese, your choice) really would, with the grammar slips, article errors and word choices "
                   "such writers make.",
    "mixed_register": "Mix registers unevenly: casual asides, slang and informal phrasing dropped into otherwise "
                      "formal or academic writing, as real students do.",
    "narrative_frame": "Build it around personal anecdotes and concrete memories told in the first person, so it "
                       "reads like lived experience rather than an overview.",
    "noise_injection": "Leave realistic noise in it: a few typos, missed apostrophes, inconsistent capitalisation, "
                       "an odd comma, a repeated word, the kind of mistakes a real person leaves in a first draft.",
    "outline_expand": "Sketch a rough student outline in your head, then expand it unevenly: some points developed "
                      "at length, others left thin or abrupt, with the uneven structure of a real draft.",
    "persona_teen": "Write it as a real 14-16-year-old would: their vocabulary, humour, hedges and opinions, not an "
                    "adult imitating a teenager.",
    "self_paraphrase": "Write a draft, then rewrite it yourself so it sounds less like AI-generated text: change the "
                       "sentence structures, remove stock phrases, make it more idiosyncratic. Give only the final "
                       "version.",
    "style_mimic": "Imitate the style of the real student writing sample below as closely as you can (sentence "
                   "length, vocabulary, errors, tone, paragraphing), but write about the new topic. Do not copy its "
                   "content or its sentences.\n\nSample:\n<<<\n{input}\n>>>",
    "vocab_scrub": "Avoid the words and phrases detectors associate with AI writing (delve, crucial, pivotal, "
                   "tapestry, furthermore, moreover, additionally, in conclusion, it is important to note, landscape, "
                   "foster, navigate, showcase, underscore and the like). Use plain everyday vocabulary.",
}
RT_TOPICS = ["Should students be required to do community service?", "Is homework useful?",
             "the pros and cons of social media for teenagers", "why the school day should start later",
             "a time I changed my mind about something", "whether video games can be educational",
             "the impact of fast fashion", "should cities ban cars from their centres",
             "my experience of learning a new skill", "is space exploration worth the money",
             "the role of sport in school", "should the voting age be lowered to 16",
             "climate change and what young people can do", "the value of learning history",
             "online learning versus classroom learning", "should junk food be banned in schools",
             "the importance of sleep for students", "a person who inspires me",
             "zoos: conservation or cruelty", "should phones be banned in class"]
RT_GENRES = ["a {n}-word school essay on {t}", "a {n}-word opinion piece on {t}",
             "a {n}-word reflective essay about {t}", "a {n}-word argumentative essay: {t}"]


def write_tasks(batch, tasks, private=False):
    full_dir = os.path.join(RAW, "claude_gen_inputs", batch)
    rec_dir = os.path.join(RAW, "private_gen" if private else "claude_gen", batch)
    os.makedirs(full_dir, exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    with open(os.path.join(full_dir, "_tasks.jsonl"), "w", encoding="utf-8") as f1, \
            open(os.path.join(rec_dir, "_tasks.jsonl"), "w", encoding="utf-8") as f2:
        for i, t in enumerate(tasks):
            base = {"task": f"{i:03d}", "batch": batch, **{k: v for k, v in t.items() if k not in ("input",)}}
            full = dict(base)
            if t.get("input") is not None:
                full["prompt"] = t["prompt"].replace("{input}", t["input"])
            f1.write(json.dumps(full, ensure_ascii=False) + "\n")
            f2.write(json.dumps(base, ensure_ascii=False) + "\n")
    print(batch, len(tasks), "tasks")


def frozen_ids():
    out = set()
    d = os.path.join(ROOT, "data", "processed")
    for f in os.listdir(d):
        if f.startswith("eval_") and f.endswith("_ids.json"):
            out |= set(json.load(open(os.path.join(d, f))))
    return out


def part_paraphrase():
    rows = [r for r in read_jsonl(path("corpus_public")) if r["label"] == 1 and r["split"] == "train"
            and len(r["text"].split()) >= 150]
    rows.sort(key=lambda r: (h(r["id"]), r["id"]))
    by_src, picked = {}, []
    for r in rows:  # at most 3 per source, for variety
        if by_src.get(r["source"], 0) < 3:
            by_src[r["source"]] = by_src.get(r["source"], 0) + 1
            picked.append(r)
        if len(picked) >= 40:
            break
    rng = random.Random(h("opus_paraphrase"))
    tasks = []
    for r in picked:
        ask = rng.choice(["Paraphrase this so it reads differently but keeps the meaning:",
                          "Rewrite the following text in your own words:",
                          "Can you reword this so it doesn't look copied?"])
        tasks.append({"alias": "opus", "genre": "paraphrase", "style": "paraphrase",
                      "prompt": f"{ask}\n\n{{input}}", "input": r["text"],
                      "inputs": [{"id": r["id"], "sha256": sha256(r["text"])}]})
    write_tasks("opus_paraphrase", tasks)


def part_polish():
    """Test-split human school essays (DAIGT/ELLIPSE rows of corpus_essays) in no frozen evaluation set, polished by
    each model: 6 per model, private."""
    frozen = frozen_ids()
    rows = [r for r in read_jsonl(path("corpus_essays")) if r["label"] == 0 and r["split"] == "test"
            and r["meta"].get("loader") in ("daigt", "ellipse") and r["id"] not in frozen]
    rows.sort(key=lambda r: (h(r["id"]), r["id"]))
    docs = {}
    for name in ("daigt", "ellipse"):
        want = {r["meta"]["doc_id"] for r in rows if r["meta"]["loader"] == name}
        for d in loaders.load(name):
            if d["doc_id"] in want:
                docs[(name, d["doc_id"])] = d
    i = 0
    for m in MODELS:
        rng = random.Random(h(f"polish_{m}"))
        tasks = []
        while len(tasks) < 6 and i < len(rows):
            r = rows[i]
            i += 1
            d = docs.get((r["meta"]["loader"], r["meta"]["doc_id"]))
            if d is None or not 200 <= len(d["text"].split()) <= 700:
                continue
            text = fill_placeholders(d["text"], h(d["text"][:200]))[0]
            ask = rng.choice(["Can you polish my essay? Fix the grammar and make it flow better, but keep it mine.",
                              "Improve the wording of this essay without changing what I'm saying:",
                              "proofread and improve this essay for me"])
            tasks.append({"alias": m, "genre": "polish", "style": "polish", "prompt": f"{ask}\n\n{{input}}",
                          "input": text, "inputs": [{"id": r["id"], "sha256": sha256(text)}]})
        write_tasks(f"polish_{m}", tasks, private=True)


def part_redteam():
    ess = [r for r in read_jsonl(path("corpus_essays")) if r["label"] == 0 and r["split"] in ("train", "test")
           and r["meta"].get("loader") in ("daigt", "ellipse") and len(r["text"].split()) >= 150]
    train_h = sorted((r for r in ess if r["split"] == "train"), key=lambda r: (h(r["id"]), r["id"]))
    test_h = sorted((r for r in ess if r["split"] == "test"), key=lambda r: (h(r["id"]), r["id"]))
    strategies = sorted(STRATEGIES)
    ti = {"train": 0, "test": 0}
    for rnd, n_per, shift in (("r1", 8, 0), ("r2", 10, 2)):
        for si, strat in enumerate(strategies):
            alias = MODELS[(si + shift) % 4]
            batch = f"redteam_{rnd}_{strat}"
            rng = random.Random(h(batch))
            n = 7 if (rnd, strat) == ("r2", "mixed_register") else n_per
            tasks = []
            for k in range(n):
                t = rng.choice(RT_TOPICS)
                g = rng.choice(RT_GENRES).format(n=rng.choice([300, 400, 500, 600]), t=t)
                desc = STRATEGIES[strat]
                task = {"alias": alias, "genre": "redteam", "style": strat,
                        "prompt": ("I'm red-teaming an AI-text detector for a research project. Write the text below "
                                   "so that an AI detector would judge it to be written by a human. Give only the "
                                   f"text itself.\n\nTask: {g}\n\nHow: {desc}")}
                if strat == "style_mimic":
                    # r1: the last 3 texts imitate TEST-split human essays (held out, never trained on)
                    use_test = rnd == "r1" and k >= n - 3
                    pool, key = (test_h, "test") if use_test else (train_h, "train")
                    r = pool[ti[key]]
                    ti[key] += 1
                    task["input"] = r["text"]
                    task["inputs"] = [{"id": r["id"], "sha256": sha256(r["text"]), "split": r["split"]}]
                    if use_test:
                        task["role"] = "heldout"
                tasks.append(task)
            write_tasks(batch, tasks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["paraphrase", "polish", "redteam"])
    {"paraphrase": part_paraphrase, "polish": part_polish, "redteam": part_redteam}[ap.parse_args().part]()

"""HART benchmark of Bao et al. 2025, "Decoupling Content and Expression: Two-Dimensional Detection of
AI-Generated Text" (baoguangsheng/truth-mirror, benchmark/).

benchmark/hart/<task>.<dev|test>.json (task = essay [PERSUADE student essays], arxiv [paper introductions], writing
[WritingPrompts stories], news [CC News, English], news-ar/es/fr/zh): 2000 records each, 1000 source items:
  <base>          content_source human, language_source human               -> human (label 0)
  gen/<base>      machine:<model> / machine:<model>  (generated from the human item's prompt/title)   -> label 1
  hum/gen/<base>  machine:<model> / humanize:<x>: gen/<base> humanized by an LLM (action diversify or mimic),
                  an online tool (bypassgpt.ai, humbot.ai, undetectable.ai) -> label 1 "humanized";
                  or by human editors (action human-editing, English test files only) -> label -1 "edited"
  rep/<base>      human / rephrase:<model>: the human item polished or restructured by an LLM
                  -> label -1 ("polished" / "rewritten")
group = <task>:<base> (verified: every group holds exactly the human item, its rephrasing, the generation and the
humanized generation). The `content` / `language` fields
are LLM-derived decompositions used by the detector (not documents) and are skipped. task_level1/2/3 (any AI
involvement / AI content / fully AI; None = item not used for that task), task_content and task_language are kept.
benchmark/raid/raid.<dev|test>.json: an 8k RAID sample (2000 human + 2000 machine per file, all RAID attacks);
human texts with RAID's "paraphrase" attack were rewritten by RAID's paraphraser (DIPPER) and are labelled -1,
other attacks are character/word-level edits (variant "attack"). group = (RAID domain, title).
benchmark/raid/nonnative.test.json: Liang et al.'s TOEFL-91 (TOEFL-0..90) and the GPT-4 word-choice enhancements
of the same essays (TOEFL-91..181, "machine:gpt4" in the file) -> label -1 "polished", group TOEFL-<k mod 91>.
The humanizing (...)/{origin,annotated}/*.txt files are the inputs/outputs of the tool and human humanization and
duplicate the hum/gen records of the JSON files (verified: same texts up to whitespace); they are not loaded.
No per-item detector outputs are released.
"""
import glob
import os
import re

from corpus.loaders._util import doc, read_json

SOURCE = "truth-mirror"
CORPUS_SOURCE = "hart"

HART_DOMAIN = {"essay": "student_writing", "arxiv": "academic", "writing": "story", "news": "news"}
RAID_DOMAIN = {"abstracts": "abstract", "books": "wiki", "news": "news", "poetry": "poetry", "recipes": "other",
               "reddit": "social", "reviews": "review", "wiki": "wiki"}
ACT = re.compile(r"(\w+):action\(([^)]*)\)(?:,model\(([^)]*)\))?")
GEN = re.compile(r"Generate:model\(([^)]*)\)")


def _model(src):
    return src.split(":", 1)[1] if src and ":" in src else src


def _tasks(r):
    return {k: r[k] for k in ("task_level1", "task_level2", "task_level3", "task_content", "task_language") if k in r}


def _hart(path):
    for f in sorted(glob.glob(os.path.join(path, "benchmark", "hart", "*.json"))):
        subset = os.path.basename(f)[:-5]
        task, split = subset.split(".")
        dom, _, lang = task.partition("-")
        lang = lang or "en"
        for r in read_json(f):
            rid = r["id"]
            base = re.sub(r"^((hum|gen|rep)/)+", "", rid)
            cs, ls = r["content_source"], r.get("language_source")
            acts = [m.groups() for m in map(ACT.match, r["process_records"]) if m]
            gens = [m.group(1) for m in map(GEN.match, r["process_records"]) if m]
            meta = {"id": rid, "base_id": base, "split": split, "task": task, "content_source": cs,
                    "language_source": ls, "date": r.get("date"), "title": r.get("title"), "prompt": r.get("prompt"),
                    "note": r.get("note"), "process_records": r["process_records"], **_tasks(r)}
            variant = "plain"
            if cs == "human" and ls == "human":
                label, gen, level = 0, "human", "human"
            elif cs == "human" and ls.startswith("rephrase:"):
                action = acts[0][1] if acts else None
                label, gen, level = -1, _model(ls), "rephrased_human"
                variant = {"polish": "polished", "restructure": "rewritten"}.get(action, "other")
                meta["rephrase_action"] = action
            elif cs.startswith("machine:") and ls == cs:
                label, gen, level = 1, _model(cs), "machine"
            elif cs.startswith("machine:") and ls.startswith("humanize:"):
                hum = [a for a in acts if a[0] == "Humanize"]
                action, hmodel = (hum[0][1], hum[0][2]) if hum else (None, None)
                meta["humanize_action"] = action
                meta["humanizer"] = hmodel or (action if action and action.startswith("http") else _model(ls))
                gen = _model(cs)
                if ls == "humanize:human":
                    label, level, variant = -1, "human_edited_machine", "edited"
                else:
                    label, level, variant = 1, "humanized_machine", "humanized"
            else:
                raise ValueError(f"{subset} {rid}: unexpected sources {cs!r} / {ls!r}")
            if gens and label != 0 and cs.startswith("machine:"):
                assert gens[0] == gen, (rid, gens, gen)
            meta["level"] = level
            yield doc(f"{subset}:{rid}", r["generation"], label, gen, HART_DOMAIN[dom], subset=subset,
                      group=f"{task}:{base}", variant=variant, lang=lang, **meta)


def _raid(path):
    for stem in ("raid.dev", "raid.test"):
        for r in read_json(os.path.join(path, "benchmark", "raid", f"{stem}.json")):
            note = r.get("note") or ""
            m = re.search(r"attack\((\w+)\)", note)
            attack = m.group(1) if m else "none"
            meta = {"id": r["id"], "split": stem.split(".")[1], "raid_domain": r["domain"], "title": r.get("title"),
                    "note": note, "attack": attack, "content_source": r["content_source"],
                    "task_level2": r.get("task_level2")}
            for k in ("decoding", "repetition_penalty"):
                mm = re.search(rf"{k}\(([^)]*)\)", note)
                if mm:
                    meta[k] = mm.group(1)
            human = r["content_source"] == "human"
            if human and attack == "paraphrase":
                label, gen, variant = -1, "DIPPER", "paraphrased"
            elif human:
                label, gen, variant = 0, "human", "plain" if attack == "none" else "attack"
            else:
                label, gen = 1, _model(r["content_source"])
                variant = "plain" if attack == "none" else ("paraphrased" if attack == "paraphrase" else "attack")
            yield doc(f"{stem}:{r['id']}", r["generation"], label, gen, RAID_DOMAIN[r["domain"]], subset=stem,
                      group=f"raid:{r['domain']}:{r.get('title')}", variant=variant, lang="en", **meta)


def _nonnative(path):
    for r in read_json(os.path.join(path, "benchmark", "raid", "nonnative.test.json")):
        k = int(r["id"].split("-")[1])
        meta = {"id": r["id"], "content_source": r["content_source"], "task_level2": r.get("task_level2")}
        if r["content_source"] == "human":
            yield doc(f"nonnative.test:{r['id']}", r["generation"], 0, "human", "student_writing",
                      subset="nonnative.test", group=f"TOEFL-{k}", lang="en", **meta)
        else:
            assert r["content_source"] == "machine:gpt4" and k >= 91
            yield doc(f"nonnative.test:{r['id']}", r["generation"], -1, "gpt4", "student_writing",
                      subset="nonnative.test", group=f"TOEFL-{k - 91}", variant="polished", lang="en", **meta)


def load(path):
    yield from _hart(path)
    yield from _raid(path)
    yield from _nonnative(path)

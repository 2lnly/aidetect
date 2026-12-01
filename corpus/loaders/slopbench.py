"""SlopBench (pablocaeg/sloptotal at 8b9f657, `tests/eval/slopbench/`, MIT).

`corpus/*.jsonl` holds every item (4,387): 1,626 human texts from 14 sources, one AI counterpart each (`pair`), 1,044
hard cases (`base` = the human or AI text they were made from) and Liang et al.'s 91 GPT-4-polished TOEFL essays.
The 811 essay items (domain "essay": TOEFL / Hewlett 8th grade / college essays, their counterparts, the polished
TOEFL set and the essay hard cases) are the `slop` evaluation set; the other 3,576 items are the other domains.

doc_id is the item id. group is the human item an item descends from. Paraphrased/humanized hard cases: generator is
the model that wrote the AI text (`base_model`), meta["tool"] the model that reworded it; polished/continued: generator
is the editing model. SlopTotal's own scores are attached in
meta["detectors"]: the pre-calibration ensemble and its 23 engines (`results-20260930.jsonl`, keyed by id and a
12-hex sha256 prefix of the text, checked here) and the calibrated leave-one-source-out score (`scores-held-out.jsonl`,
human/AI/paraphrased/humanized items only). The 50/100-word cut scores (`results-short-*.jsonl`) score derived
fragments whose text is not released and are not attached.
"""
import hashlib
import json
import os

from corpus.loaders._util import doc, files, read_jsonl

SOURCE = "frontier/pablocaeg_sloptotal"
CORPUS_SOURCE = "frontier"
FAMILY = "frontier:pablocaeg"

BENCH = os.path.join("tests", "eval", "slopbench")
DOMAIN = {"essay": "essay", "news": "news", "review": "review", "social": "social", "encyclopedia": "wiki",
          "creative": "story", "explanation": "qa", "qa": "qa", "academic": "abstract", "literature": "other"}
POPULATION = {"essay-toefl": "TOEFL", "essay-hewlett": "US 8th grade", "essay-college": "college",
              "mixed-toefl-polished": "TOEFL"}
HARD = {"ai-paraphrased": (1, "paraphrased"), "ai-humanized": (1, "humanized"),
        "human-ai-polished": (-1, "polished"), "mixed-continued": (-1, "continued")}
COPY = ("date", "ref", "license", "note", "seed", "prompt", "temperature", "pair", "base", "base_model", "words",
        "human_words")


def load(path):
    bench = os.path.join(path, BENCH)
    rows = []
    for f in files(os.path.join(bench, "corpus"), (".jsonl",)):
        subset = os.path.basename(f)[:-len(".jsonl")]
        rows += [(subset, r) for r in read_jsonl(f)]
    byid = {r["id"]: r for _, r in rows}
    scored = {r["id"]: r for r in read_jsonl(os.path.join(bench, "results-20260930.jsonl"))}
    held = {r["id"]: r for r in read_jsonl(os.path.join(bench, "scores-held-out.jsonl"))}

    def human_of(r):
        if r["label"] == "human":
            return r["id"]
        if r["source"] == "mixed-toefl-polished":  # Liang's polished file is in the same order as TOEFL_real_91
            return "essay-toefl-" + r["id"].rsplit("-", 1)[1]
        if "pair" in r:
            return r["pair"]
        return human_of(byid[r["base"]])

    for subset, r in rows:
        text = r["text"]
        sha = hashlib.sha256(text.encode()).hexdigest()
        if r["label"] == "human":
            label, gen, variant = 0, "human", "plain"
        elif r["source"] == "mixed-toefl-polished":
            label, gen, variant = -1, "gpt-4", "polished"  # "The TOEFL essays with word choice polished by GPT-4"
        elif r.get("variant"):
            (label, variant), gen = HARD[r["variant"]], r["model"]
            if label == 1:  # AI text reworded by a second model: generator = original model, tool = the rewriter
                gen = r["base_model"]
        else:
            label, gen, variant = 1, r["model"], "plain"
        base = byid[r["base"]] if "base" in r else None
        sb_source = r["source"]
        meta = {k: r[k] for k in COPY if k in r}
        meta.update(sb_source=sb_source, sb_label=r["label"], sb_variant=r.get("variant", ""), sb_domain=r["domain"],
                    sha256=sha)
        if base is not None:
            meta["base_label"] = base["label"]
            if label == 1:
                meta["tool"] = r["model"] + " (prompted rewrite, make_hard.py)"
        if sb_source in POPULATION:
            meta["population"] = POPULATION[sb_source]
        det = {}
        s = scored.get(r["id"])
        if s is not None:
            key_hash = s["key"].split(":", 1)[1]
            if sha.startswith(key_hash):
                det.update(sloptotal_precal=s["overall"], sloptotal_verdict=s["verdict"], sloptotal_engines=s["engines"])
            else:
                meta["score_text_mismatch"] = key_hash
        h = held.get(r["id"])
        if h is not None and det:
            det["sloptotal_calibrated"] = h["fitted"]
        if det:
            meta["detectors"] = det
        yield doc(r["id"], text, label, gen, DOMAIN[r["domain"]], subset=subset, group=human_of(r), variant=variant,
                  **meta)

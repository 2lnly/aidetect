"""APT-Eval, Saha & Feizi 2025, "Almost AI, Almost Human: The Challenge of Detecting AI-Polished Writing"
(ShoumikSaha/ai-polished-text).

data/HWT_original_data.csv: the 300 human originals (id 1..300; domains blog, speech, game_review, news,
paper_abstract, email_content). data/merged_mgt_hwt_data.csv: the 600-text detector-calibration set = 300 fully
machine-generated texts (ids 1..300; Dolly, StableLM, ChatGLM, ChatGPT-turbo, GPT4, ChatGPT on TruthfulQA /
NarrativeQA / SQuAD1 questions) followed by the same 300 human originals (ids 301..600 = HWT id + 300).
data/polished/polished_texts_<level>_<polisher>.csv: the released APT-Eval polished texts; `id` is the HWT id of the
original. Levels: degree-based (extreme_minor, minor, slight_major, major) and percentage-based (1..75 %).
data/polished_json/<same stem>.json: the same polishes before the authors' filter (sem_similarity >= 0.85,
data/json_to_csv.py) with the polisher model name and distance metrics; joined into meta by id. Polishes that the
filter removed (and polished_texts_sentence_50.json, a 32-item side experiment) are not part of APT-Eval and are
skipped (they include outright refusals). Per-item detector scores in results/<detector>/*_predictions.json
({id, score}, raw detector scores whose direction depends on the detector) are joined into meta["detectors"];
the un-suffixed results/<det>/polished<N>_predictions.json files (polisher not named) are ignored.
"""
import math
import os

from corpus.loaders._util import doc, read_csv, read_json

SOURCE = "ai-polished-text"
CORPUS_SOURCE = "ai_polished"

DOMAIN = {"blog": "web", "speech": "speech", "game_review": "review", "news": "news", "paper_abstract": "abstract",
          "email_content": "email", "TruthfulQA_LLMs": "qa", "NarrativeQA_LLMs": "qa", "SQuAD1_LLMs": "qa"}
POLISHER = {"gpt": "gpt-4o", "deepseek": "deepseek-chat", "llama70b": "llama3.1-70b", "llama": "Llama3-8B-Instruct",
            "llama2": "Meta-Llama-2-7b-chat"}
DEGREES = ["extreme_minor", "minor", "slight_major", "major"]
PERCENTS = ["1", "5", "10", "20", "35", "50", "75"]
DETECTORS = ["binoculars", "chatgpt-roberta", "detectgpt", "fastdetectgpt", "gltr", "gpt2-base", "gpt2-large",
             "gptzero", "llmdet", "pangram", "radar", "winston_ai", "zerogpt"]


def _score(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _preds(path, name):
    """{detector: {id: score}} from results/<detector>/<name>_predictions.json."""
    out = {}
    for det in DETECTORS:
        f = os.path.join(path, "results", det, f"{name}_predictions.json")
        if os.path.exists(f):
            out[det] = {int(it["id"]): _score(it["score"]) for it in read_json(f)}
    return out


def _det(preds, i):
    return {det: s[i] for det, s in preds.items() if i in s}


def _clean(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load(path):
    data = os.path.join(path, "data")
    mgt_preds = _preds(path, "mgt_hwt")
    merged = list(read_csv(os.path.join(data, "merged_mgt_hwt_data.csv")))
    hwt = list(read_csv(os.path.join(data, "HWT_original_data.csv")))
    hwt_text = {r["id"]: r["generation"] for r in hwt}
    # human originals
    for r in hwt:
        i = int(r["id"])
        assert r["model"] == "human"
        yield doc(f"HWT:{i}", r["generation"], 0, "human", DOMAIN[r["domain"]], subset="HWT_original_data",
                  group=f"HWT:{i}", lang="en", id=i, dataset_domain=r["domain"], merged_mgt_hwt_id=i + 300,
                  detectors=_det(mgt_preds, i + 300))
    # fully machine-generated texts of the calibration set (the human half repeats HWT_original_data)
    for r in merged:
        i = int(r["id"])
        if r["model"] == "human":
            assert hwt_text[str(i - 300)] == r["generation"], i
            continue
        yield doc(f"MGT:{i}", r["generation"], 1, r["model"], DOMAIN[r["domain"]], subset="merged_mgt_hwt_data",
                  lang="en", id=i, dataset_domain=r["domain"], merged_mgt_hwt_id=i, detectors=_det(mgt_preds, i))
    # AI-polished human texts
    for kind, levels in (("degree", DEGREES), ("percentage", PERCENTS)):
        for level in levels:
            for pol in ("gpt", "llama70b", "llama", "llama2", "deepseek"):
                stem = f"polished_texts_{level}_{pol}"
                f = os.path.join(data, "polished", f"{stem}.csv")
                if not os.path.exists(f):
                    continue
                js = {str(j["id"]): j for j in read_json(os.path.join(data, "polished_json", f"{stem}.json"))}
                rname = f"polished_{level}_{pol}" if kind == "degree" else f"polished{level}_{pol}"
                preds = _preds(path, rname)
                for r in read_csv(f):
                    i = int(r["id"])
                    j = js[r["id"]]
                    assert j["polished"] == r["generation"] and j["original"] == hwt_text[r["id"]], (stem, i)
                    meta = {"id": i, "dataset_domain": r["domain"], "attack": r["attack"], "polish_kind": kind,
                            "polish_level": level, "polisher": pol, "polisher_model": j.get("model"),
                            "detectors": _det(preds, i)}
                    for k in ("polish_ratio", "polish_type", "levenshtein_distance", "jaccard_distance",
                              "sem_similarity"):
                        if k in j:
                            meta[k] = _clean(j[k])
                    yield doc(f"{stem}:{i}", r["generation"], -1, POLISHER[pol], DOMAIN[r["domain"]], subset=stem,
                              group=f"HWT:{i}", variant="polished", lang="en", **meta)

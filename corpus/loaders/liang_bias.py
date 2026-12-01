"""Liang et al. 2023, "GPT detectors are biased against non-native English writers" (ChatGPT-Detector-Bias).

Data_and_Results/{Human_Data,GPT_Data}/<set>/data.json holds the texts (list of {"document", ["prompt"], ["type"]});
name.json the set's name/kind/model; <Detector>.json the 2023 outputs of seven detectors, item-aligned with data.json
(each row repeats the scored "document", so a score is only kept when that text equals the data.json text).

Pairings (verified on the files): TOEFL_gpt4polished[i] is GPT-4's word-choice enhancement of TOEFL_real[i];
HewlettStudentEssay_GPTsimplify[i] is GPT-4's simplification of HewlettStudentEssay_real[i]; CS224N_gpt3[i] was
generated from the title of CS224N_real[i] and CS224N_gpt3PromptEng[i] is its "technical language" self-edit;
CollegeEssay_gpt3PromptEng[i] is the "literary language" self-edit of CollegeEssay_gpt3[i] (the 31 ChatGPT essays
answer college prompts and are not paired with the 70 real essays).
"""
import json
import os

from corpus.loaders._util import doc, read_json

SOURCE = "ChatGPT-Detector-Bias"
CORPUS_SOURCE = "liang_bias"

DETECTORS = ["Crossplag", "GPTZero", "HFOpenAI", "OriginalityAI", "Quil", "Sapling", "ZeroGPT"]
GPTZERO_EXTRA = ["perplexity", "overall_burstiness", "completely_generated_prob", "average_generated_prob"]
MODEL = {"GPT3": "ChatGPT-3.5", "GPT4": "GPT-4"}

# set -> (label, variant, domain, group prefix)
SETS = {
    "Human_Data/TOEFL_real_91": (0, "plain", "student_writing", "TOEFL"),
    "Human_Data/TOEFL_gpt4polished_91": (-1, "polished", "student_writing", "TOEFL"),
    "Human_Data/HewlettStudentEssay_real_88": (0, "plain", "student_writing", "Hewlett"),
    "Human_Data/HewlettStudentEssay_GPTsimplify_88": (-1, "edited", "student_writing", "Hewlett"),
    "Human_Data/CollegeEssay_real_70": (0, "plain", "essay", None),
    "Human_Data/CS224N_real_145": (0, "plain", "abstract", "CS224N"),
    "GPT_Data/CollegeEssay_gpt3_31": (1, "plain", "essay", "CollegeEssay_gpt3"),
    "GPT_Data/CollegeEssay_gpt3PromptEng_31": (1, "prompted_style", "essay", "CollegeEssay_gpt3"),
    "GPT_Data/CS224N_gpt3_145": (1, "plain", "abstract", "CS224N"),
    "GPT_Data/CS224N_gpt3PromptEng_145": (1, "prompted_style", "abstract", "CS224N"),
}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load(path):
    base = os.path.join(path, "Data_and_Results")
    for rel, (label, variant, domain, gprefix) in SETS.items():
        d = os.path.join(base, rel)
        name = read_json(os.path.join(d, "name.json"))
        data = read_json(os.path.join(d, "data.json"))
        det = {}
        for k in DETECTORS:
            f = os.path.join(d, f"{k}.json")
            if os.path.exists(f):
                det[k] = read_json(f)
                assert len(det[k]) == len(data), (rel, k)
        subset = rel.split("/")[1]
        generator = "human" if label == 0 else MODEL[name["model"]]
        for i, r in enumerate(data):
            text = r["document"]
            scores, mismatch = {}, []
            for k, rows in det.items():
                row = rows[i]
                if row.get("document") != text:
                    mismatch.append(k)
                    continue
                scores[k] = _num(row.get("score"))
                if k == "GPTZero":
                    for x in GPTZERO_EXTRA:
                        if x in row:
                            scores[f"GPTZero_{x}"] = _num(row[x])
                if k == "HFOpenAI" and "token_length" in row:
                    scores["HFOpenAI_token_length"] = _num(row["token_length"])
            meta = {"item_index": i, "set_name": name.get("name"), "set_kind": name.get("kind"),
                    "set_model": name.get("model"), "human_data_group": rel.split("/")[0], "detectors": scores}
            if mismatch:
                meta["detector_text_mismatch"] = mismatch
            if "type" in r:
                meta["college"] = r["type"]
            if "prompt" in r:
                p = r["prompt"]
                # edit prompts are "<instruction>\n<source text>": keep only the instruction
                meta["prompt"] = p if rel == "GPT_Data/CollegeEssay_gpt3_31" else p.split("\n", 1)[0].strip()
            yield doc(f"{subset}:{i}", text, label, generator, domain, subset=subset,
                      group=None if gprefix is None else f"{gprefix}:{i}", variant=variant, lang="en", **meta)

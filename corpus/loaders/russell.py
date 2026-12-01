"""Russell, Karpinska & Iyyer 2025, "People who frequently use ChatGPT for writing tasks are accurate and robust
detectors of AI-generated text" (human_detectors).

human_detectors.json: {"0".."299": record}. Five experiment batches (generation_model = gpt-4o, paraphrased_gpt-4o,
claude, o1-pro, humanized_o1-pro) of 30 prompt_ids each; every (generation_model, prompt_id) holds one human article
(ground_truth "Human-written") and the AI article written from that article's title and subtitle (same title).
The 150 human articles are all distinct. Human records also carry the batch's generation_model: it names the batch,
not an author. paraphrased_gpt-4o = GPT-4o articles paraphrased sentence by sentence
(prompts/paraphrase_prompts/paraphrase_sent.txt); humanized_o1-pro = o1-pro articles generated with the evasion
prompt (prompts/humanizer_prompts/evade_*.txt: write the article while avoiding the AI tells of a detection guide),
i.e. a generation-time style prompt, not a rewrite.
Detector outputs (Pangram, GPTZero: stringified Python dicts, parsed with ast.literal_eval; e5-LoRA, RADAR,
Binoculars) and the five expert annotators' guesses/confidences are kept in meta.
"""
import ast
import os

from corpus.loaders._util import doc, read_json

SOURCE = "human_detectors"
CORPUS_SOURCE = "russell"

# generation_model -> (generator, variant)
GEN = {"gpt-4o": ("gpt-4o", "plain"), "paraphrased_gpt-4o": ("gpt-4o", "paraphrased"), "claude": ("claude", "plain"),
       "o1-pro": ("o1-pro", "plain"), "humanized_o1-pro": ("o1-pro", "prompted_style")}


def _lit(s):
    if not isinstance(s, str):
        return s
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


def _f(v):
    v = _lit(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def _detectors(r):
    out = {}
    for name in ("pangram", "pangram_humanizers"):
        p = _lit(r.get(name))
        if isinstance(p, dict):
            out[name] = _f(p.get("ai_likelihood"))
            out[f"{name}_prediction"] = _lit(p.get("prediction"))
            llm = _lit(p.get("llm_prediction"))
            if isinstance(llm, dict) and llm:
                out[f"{name}_llm_prediction"] = {k: _f(v) for k, v in llm.items()}
    g = _lit(r.get("gptzero"))
    if isinstance(g, dict) and g.get("documents"):
        d = g["documents"][0]
        out["gptzero"] = _f(d.get("completely_generated_prob"))
        cp = _lit(d.get("class_probabilities"))
        if isinstance(cp, dict):
            for k, v in cp.items():
                out[f"gptzero_prob_{k}"] = _f(v)
        for k in ("predicted_class", "document_classification", "confidence_category"):
            if k in d:
                out[f"gptzero_{k}"] = _lit(d[k])
        out["gptzero_average_generated_prob"] = _f(d.get("average_generated_prob"))
        out["gptzero_version"] = _lit(g.get("version"))
    for k in ("e5_lora", "RADAR"):
        if k in r:
            out[k] = _f(r[k])
    for k in ("binoculars_lowfpr", "binoculars_accuracy"):
        if k in r:
            out[k] = r[k]
    return out


def load(path):
    data = read_json(os.path.join(path, "human_detectors.json"))
    for key in sorted(data, key=int):
        r = data[key]
        gm = r["generation_model"]
        human = r["ground_truth"] == "Human-written"
        assert human or r["ground_truth"] == "AI-generated", r["ground_truth"]
        generator, variant = ("human", "plain") if human else GEN[gm]
        annotators = {}
        for i in range(1, 6):
            a = r.get(f"annotator_{i}")
            if isinstance(a, dict):
                annotators[str(i)] = {"guess": a.get("guess"), "confidence": a.get("confidence")}
        meta = {"key": key, "id": r.get("id"), "prompt_id": r.get("prompt_id"), "generation_model": gm,
                "ground_truth": r["ground_truth"], "title": r.get("title"), "subtitle": r.get("sub-title"),
                "author": r.get("author"), "publication": r.get("source"), "issue": r.get("issue"),
                "section": r.get("section"), "link": r.get("link"), "detectors": _detectors(r),
                "expert_annotators": annotators, "majority_vote": r.get("majority_vote"),
                "expert_majority_vote": r.get("expert_majority_vote")}
        yield doc(key, r["article"], 0 if human else 1, generator, "news", subset=gm,
                  group=f"{gm}:{r['prompt_id']}", variant=variant, lang="en", **meta)

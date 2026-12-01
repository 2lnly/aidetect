"""MixSet (Chen et al., NAACL Findings 2024, "LLM-as-a-Coauthor: mixed human-written and machine-generated text";
github.com/Dongping-Chen/MixSet).

Files read:
  data/selected_pure_data/HWT_original_data.json  300 human texts (blog, speech, game_review, news, paper_abstract,
                                                  email_content)                           -> label 0
  data/selected_pure_data/MGT_original_data.json  300 machine texts (answers for TruthfulQA / NarrativeQA / SQuAD1
                                                  by Dolly, StableLM, ChatGLM, ChatGPT(-turbo), GPT4) -> label 1 plain
  data/MixSet/separated_files/<op>.json           12 x 300 revisions, keyed by the HWT/MGT id:
    {gpt4,2llama}_polish_token / _polish_sentence   LLM polishes human text   -> -1 "polished"
    {gpt4,2llama}_complete                          LLM completes human text  -> -1 "continued"
    {gpt4,2llama}_rewrite                           LLM rewrites human text   -> -1 "rewritten"
    {gpt4,2llama}_humanize                          LLM rewrites machine text to sound human
                                                    -> 1 "humanized", generator = the humanizing LLM, meta source_model
    MGT_polish_token / MGT_polish_sentence          the paper's "Adapt" operation: humans revise machine text at
                                                    token / sentence level (no LLM prefix = human operator)
                                                    -> 1 "edited", generator = the original model, meta reviser=human
  The operation is kept in meta["operation"], the dataset's binary label in meta["mixset_binary"] (it counts
  humanized MGT as HWT) and the official split (first 250 per file train, last 50 test) in meta["mixset_split"].
group = "HWT:<id>" / "MGT:<id>" shared by a source text and all its revisions. The 2llama prefix is LLaMA-2
(generator "llama2"). Source sentences inside separated files are only yielded when they differ from the pure data
(MGT_polish_* and 2llama_humanize partly revise other MGT samples); revisions identical to their source are skipped.

Skipped: data/MixSet/Mixset_{train,test}.json (re-packaging of the separated files with new ids: every
original/revised pair is matched exactly in separated_files). The full pure HWT/MGT corpora are on OneDrive only.
"""
import os

from ._util import doc, read_json

SOURCE = "MixSet"

DOMAIN = {"blog": "social", "speech": "speech", "game_review": "review", "news": "news",
          "paper_abstract": "abstract", "email_content": "email", "TruthfulQA_LLMs": "qa",
          "NarrativeQA_LLMs": "qa", "SQuAD1_LLMs": "qa"}
LLM = {"gpt4": "gpt4", "2llama": "llama2"}
OPS = {"polish_token": "polished", "polish_sentence": "polished", "complete": "continued", "rewrite": "rewritten",
       "humanize": "humanized"}


def load(path):
    pure = os.path.join(path, "data", "selected_pure_data")
    human, machine = {}, {}
    for i, x in enumerate(read_json(os.path.join(pure, "HWT_original_data.json"))):
        human[x["id"]] = x["HWT_sentence"]
        yield doc(f"selected_pure_data/HWT_original_data.json:{i}", x["HWT_sentence"], 0, "human",
                  DOMAIN[x["category"]], subset="HWT_original", group=f"HWT:{x['id']}", category=x["category"],
                  mixset_id=x["id"])
    for i, x in enumerate(read_json(os.path.join(pure, "MGT_original_data.json"))):
        machine[x["id"]] = x["MGT_sentence"]
        yield doc(f"selected_pure_data/MGT_original_data.json:{i}", x["MGT_sentence"], 1, x["model"],
                  DOMAIN[x["category"]], subset="MGT_original", group=f"MGT:{x['id']}", category=x["category"],
                  mixset_id=x["id"])

    sdir = os.path.join(path, "data", "MixSet", "separated_files")
    for f in sorted(os.listdir(sdir)):
        if not f.endswith(".json"):
            continue
        cat = f[:-5]
        prefix, op = cat.split("_", 1)
        rel = f"MixSet/separated_files/{f}"
        for i, x in enumerate(read_json(os.path.join(sdir, f))):
            out = next(v for k, v in x.items() if k.endswith("_output"))
            domain = DOMAIN[x["category"]]
            meta = {"operation": op if prefix != "MGT" else op.replace("polish", "adapt"), "mixset_category": cat,
                    "mixset_split": "train" if i < 250 else "test", "category": x["category"], "mixset_id": x["id"]}
            if "HWT_sentence" in x:
                src, group = x["HWT_sentence"], f"HWT:{x['id']}"
                if src != human.get(x["id"]):
                    yield doc(f"{rel}:{i}:source", src, 0, "human", domain, subset="HWT_original", group=group,
                              category=x["category"], mixset_id=x["id"])
                if out.strip() and out != src:
                    yield doc(f"{rel}:{i}", out, -1, LLM[prefix], domain, subset=cat, group=group,
                              variant=OPS[op], mixset_binary="MGT", **meta)
                continue
            src, group, model = x["MGT_sentence"], f"MGT:{x['id']}", x["model"]
            if " ".join(src.split()) != " ".join(machine.get(x["id"], "").split()):
                yield doc(f"{rel}:{i}:source", src, 1, model, domain, subset="MGT_original", group=group,
                          category=x["category"], mixset_id=x["id"], from_file=cat)
            if not out.strip() or out.strip() == src.strip():
                continue
            if prefix == "MGT":  # human "adapt" of machine text
                yield doc(f"{rel}:{i}", out, 1, model, domain, subset=cat, group=group, variant="edited",
                          reviser="human", mixset_binary="MGT", **meta)
            else:
                yield doc(f"{rel}:{i}", out, 1, LLM[prefix], domain, subset=cat, group=group, variant="humanized",
                          source_model=model, mixset_binary="HWT", **meta)

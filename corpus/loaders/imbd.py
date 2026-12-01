"""ImBD ("Imitate Before Detect", machine-revised text detection; github.com/Jiaqi-Chen-00/ImBD).

Files: data/<task>/<model>/<dataset>_<task>_<model>.raw_data.json and data/ai_detection_3000_polish.raw_data.json,
data/multilang/data/<Language>_{train_500,test_150}_polish_gpt-3.5-turbo.raw_data.json, plus the bare human sets
data/{xsum,squad,writing,pubmed}.raw_data.json. Every file is {"original": [human texts], "rewritten": [LLM output]}
with index-aligned lists.

Tasks (tools/data_builder_gpts/*.ipynb):
  polish     LLM polishes the human paragraph               -> label -1, variant "polished"
  rewrite    LLM paraphrases the human paragraph            -> label -1, variant "rewritten"
  expand     "Expand but not extend the paragraph"          -> label -1, variant "edited"
  generation LLM writes a ~150-word article starting with the first 30 tokens of the human text
                                                             -> label 1, variant "plain", continuation_of_prefix
Human originals of every file are yielded (label 0); the builder deduplicates them by text.
group = "<dataset>:<index of the human text in its first occurrence>" so a human text and all its revisions share it.

Skipped: data/truncation/ (the xsum polish pairs cut to 30..180 words by tools/truncation.py, plus a 10-pair copy:
prefixes of documents already yielded), ai_detection_500_polish (a strict subset of ai_detection_3000_polish),
*_prompt.json (prompts), results/ and local_infer_ref/ (detector scores), revisions identical to their original.
Multilingual polish data (Chinese, Spanish, Portuguese) is yielded with lang set.
"""
import os

from ._util import doc, read_json

SOURCE = "ImBD"

DOMAIN = {"xsum": "news", "squad": "wiki", "writing": "story", "pubmed": "medical", "ai_detection": "web",
          "Chinese": "other", "Spanish": "other", "Portuguese": "other"}
LANG = {"Chinese": "zh", "Spanish": "es", "Portuguese": "pt"}
TASK = {"polish": (-1, "polished"), "rewrite": (-1, "rewritten"), "expand": (-1, "edited"),
        "generation": (1, "plain")}
BASE = ["xsum", "squad", "writing", "pubmed"]


def _jobs(data):
    """(relative path, dataset, task, model) for every paired file, in a fixed order."""
    out = []
    for task in ["polish", "rewrite", "expand", "generation"]:
        tdir = os.path.join(data, task)
        for model in sorted(os.listdir(tdir)):
            for f in sorted(os.listdir(os.path.join(tdir, model))):
                if f.endswith(".raw_data.json"):
                    out.append((f"data/{task}/{model}/{f}", f.split("_")[0], task, model))
    out.append(("data/ai_detection_3000_polish.raw_data.json", "ai_detection", "polish", "gpt-3.5-turbo"))
    mdir = os.path.join(data, "multilang", "data")
    for f in sorted(os.listdir(mdir)):
        if f.endswith(".raw_data.json"):
            out.append((f"data/multilang/data/{f}", f.split("_")[0], "polish", "gpt-3.5-turbo"))
    return out


def load(path):
    groups = {}  # (dataset, human text) -> group id

    def group_of(dataset, text, idx):
        return groups.setdefault((dataset, text), f"{dataset}:{idx}")

    for ds in BASE:
        rel = f"data/{ds}.raw_data.json"
        for i, t in enumerate(read_json(os.path.join(path, rel))["original"]):
            g = group_of(ds, t, i)
            yield doc(f"{rel}:{i}", t, 0, "human", DOMAIN[ds], subset=ds, group=g, lang="en")

    for rel, ds, task, model in _jobs(os.path.join(path, "data")):
        d = read_json(os.path.join(path, rel))
        subset = f"{task}/{model}/{ds}" if ds in BASE else os.path.basename(rel).replace(".raw_data.json", "")
        domain, lang = DOMAIN[ds], LANG.get(ds, "en")
        label, variant = TASK[task]
        for i, (o, r) in enumerate(zip(d["original"], d["rewritten"])):
            # human texts of the bare base sets already have "<dataset>:<index>"; others get file:index
            g = group_of(ds, o, f"{subset}:{i}")
            yield doc(f"{rel}:{i}:original", o, 0, "human", domain, subset=subset, group=g, lang=lang, task=task)
            if not isinstance(r, str) or not r.strip() or r == o:
                continue
            meta = {"task": task, "dataset": ds}
            if task == "generation":
                meta["continuation_of_prefix"] = True
            yield doc(f"{rel}:{i}:rewritten", r, label, model, domain, subset=subset, group=g, variant=variant,
                      lang=lang, **meta)

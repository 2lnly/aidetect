"""Text Fluoroscopy (Yu et al., EMNLP 2024; repo Text-Fluoroscopy).

dataset/processed_data/*.json are lists of {"text", "result"}; result "0" = human, "1" = AI (checked: the "0" texts
of the XSum/Writing files are exactly the Fast-DetectGPT originals, the "1" texts its samples). The parallel
dataset/labels/*.pt files are torch pickles and are not read.

  HC3_en_{train,valid,test}.json  HC3 English answers (human vs ChatGPT), domain "qa", generator "chatgpt". Rows are
      ordered by question (mostly human, ChatGPT; sometimes an extra ChatGPT answer): group = "<file>:<n>", one per
      run of human answers followed by ChatGPT answers (an occasional extra AI answer joins the previous question's
      group, which only over-groups).
  {Xsum,writing,pub}_gpt3.5-turbo / gpt4-{Xsum,writing,pub}-gpt3.5 / {xsum,writing,pub}_claude-3-opus-20240229-gpt3.5
      DetectGPT-style pairs (strictly alternating human, AI) for gpt-3.5-turbo, gpt-4 and claude-3-opus-20240229 (the
      "-gpt3.5" suffix is unexplained; the gpt-4 XSum/Writing texts equal Fast-DetectGPT's gpt-4 data). XSum/Writing:
      the AI text continues/restarts from the human text's first 30 tokens (meta continuation_of_prefix=True,
      shared_prefix_words; Claude keeps only ~4 words). PubMed files hold only the answers (the "Question: .."
      prefix is stripped): human = PubMedQA long answer, AI = the model's answer to the same question
      (continuation_of_prefix=False). group = "<dataset>:<sha1 of the human text's first 30 words>" (same key as the
      fastdetectgpt loader for XSum/Writing; for PubMed the key is computed on the answer text).

Skipped: dataset/labels/*.pt (labels duplicated by "result"; torch pickles), code and figures.
"""
import os

from ._util import doc, read_json
from .fastdetectgpt import group_key, shared_prefix_words

SOURCE = "Text-Fluoroscopy"

# file stem -> (dataset, generator)
PAIRED = {
    "Xsum_gpt3.5-turbo": ("xsum", "gpt-3.5-turbo"),
    "writing_gpt-3.5-turbo": ("writing", "gpt-3.5-turbo"),
    "pub_gpt-3.5-turbo": ("pubmed", "gpt-3.5-turbo"),
    "gpt4-Xsum-gpt3.5": ("xsum", "gpt-4"),
    "gpt4-writing-gpt3.5": ("writing", "gpt-4"),
    "gpt4-pub-gpt3.5": ("pubmed", "gpt-4"),
    "xsum_claude-3-opus-20240229-gpt3.5": ("xsum", "claude-3-opus-20240229"),
    "writing_claude-3-opus-20240229-gpt3.5": ("writing", "claude-3-opus-20240229"),
    "pub_claude-3-opus-20240229-gpt3.5": ("pubmed", "claude-3-opus-20240229"),
}
HC3 = ["HC3_en_train", "HC3_en_valid", "HC3_en_test"]
DOMAIN = {"xsum": "news", "writing": "story", "pubmed": "medical"}


def load(path):
    base = os.path.join(path, "dataset", "processed_data")
    present = {f[:-5] for f in os.listdir(base) if f.endswith(".json")}
    unknown = present - set(PAIRED) - set(HC3)
    if unknown:
        raise ValueError(f"unmapped Text-Fluoroscopy files: {sorted(unknown)}")
    for stem in HC3:
        rel = f"dataset/processed_data/{stem}.json"
        rows = read_json(os.path.join(path, rel))
        seg, prev = 0, None
        for i, r in enumerate(rows):
            label = int(r["result"])
            if label == 0 and prev == 1:
                seg += 1
            prev = label
            if not r["text"].strip():
                continue
            yield doc(f"{rel}:{i}", r["text"], label, "human" if label == 0 else "chatgpt", "qa", subset=stem,
                      group=f"{stem}:{seg}", dataset="HC3")
    for stem in sorted(PAIRED):
        ds, gen = PAIRED[stem]
        rel = f"dataset/processed_data/{stem}.json"
        rows = read_json(os.path.join(path, rel))
        labels = [str(r["result"]) for r in rows]
        if labels != ["0", "1"] * (len(rows) // 2):
            raise ValueError(f"{rel}: rows are not alternating human/AI pairs")
        for i in range(0, len(rows), 2):
            h, a = rows[i]["text"], rows[i + 1]["text"]
            g = group_key(ds, h)
            yield doc(f"{rel}:{i}", h, 0, "human", DOMAIN[ds], subset=stem, group=g, dataset=ds, pair=i // 2)
            yield doc(f"{rel}:{i + 1}", a, 1, gen, DOMAIN[ds], subset=stem, group=g, dataset=ds, pair=i // 2,
                      continuation_of_prefix=ds != "pubmed", shared_prefix_words=shared_prefix_words(h, a))

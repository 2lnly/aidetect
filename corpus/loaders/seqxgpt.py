"""SeqXGPT (Wang et al., EMNLP 2023, sentence-level AI-generated text detection; github.com/Jihuai-wpy/SeqXGPT).

SeqXGPT/dataset/<folder>/<model>_lines.jsonl, models gpt2, gptneo, gptj, llama, gpt3 (label "gpt3re") and human;
sources are mixed (XSum/BBC news, Wikipedia, PubMed/arXiv abstracts, IMDb, Reddit, WikiHow...) without a per-row
field, so domain is "other".
  SeqXGPT-Bench/en_*_lines.jsonl (6000 per file, llama 5904) and OOD sentence-level detection dataset/*_lines.jsonl
      (200 per file): AI rows are {"text", "prompt_len"}: text[:prompt_len] is the human-written opening sentences,
      the rest was written by the model -> label -1 variant "mixed_spans", meta human_span / ai_span (character
      offsets) and prompt_len; human rows -> label 0.
  document-level detection dataset/*_lines.jsonl (200 per file): AI rows are whole model documents continuing a
      short human prompt (~2% of the text, no boundary given) -> label 1 plain, meta continuation_of_prefix (False
      for the gpt3re rows, which share no opening with any human document); human
      rows (all also in Bench/OOD) -> label 0.
Generators as given: gpt2, gptneo, gptj, llama, gpt3re (README: GPT-2 xl, GPT-Neo 2.7B, GPT-J 6B, LLaMA 7B for the
open models; gpt3re = GPT-3.x regeneration of the continuation).
group = "<bench|ood|doc>:<index of the human document>" whose opening the AI row shares (first 80/40 characters of
the human prompt; ~30 BBC documents with identical boilerplate openings share a group); unmatched rows get their own.
Skipped: AI rows with no AI text after prompt_len (prompt_len >= len(text) or only whitespace after it: 733 in
Bench, 67 in OOD).
"""
import os

from ._util import doc, read_jsonl

SOURCE = "SeqXGPT"

FOLDERS = [("SeqXGPT-Bench", "bench", "en_"), ("OOD sentence-level detection dataset", "ood", ""),
           ("document-level detection dataset", "doc", "")]
MODELS = ["human", "gpt2", "gptneo", "gptj", "llama", "gpt3"]


def load(path):
    base = os.path.join(path, "SeqXGPT", "dataset")
    k80, k40 = {}, {}
    for folder, short, pre in FOLDERS[:2]:  # human openings -> group ids
        for i, r in enumerate(read_jsonl(os.path.join(base, folder, f"{pre}human_lines.jsonl"))):
            k80.setdefault(r["text"][:80], f"{short}:{i}")
            k40.setdefault(r["text"][:40], f"{short}:{i}")

    def group_of(text, pl, own):
        if pl is None or pl >= 80:
            g = k80.get(text[:80])
            if g:
                return g
        if pl is None or pl >= 40:
            g = k40.get(text[:40])
            if g:
                return g
        return own

    for folder, short, pre in FOLDERS:
        for m in MODELS:
            fname = f"{pre}{m}_lines.jsonl"
            rel = f"{folder}/{fname}"
            subset = f"{short}/{m}"
            for i, r in enumerate(read_jsonl(os.path.join(base, folder, fname))):
                t = r["text"]
                if not t.strip():
                    continue
                if m == "human":
                    yield doc(f"{rel}:{i}", t, 0, "human", "other", subset=subset,
                              group=group_of(t, None, f"{short}:{i}"), seqxgpt_label="human")
                    continue
                gen = r["label"]
                pl = r.get("prompt_len")
                own = f"{subset}:{i}"
                if pl is None:
                    g = group_of(t, None, own)
                    yield doc(f"{rel}:{i}", t, 1, gen, "other", subset=subset, group=g,
                              continuation_of_prefix=g != own, seqxgpt_label=gen)
                elif pl < len(t) and t[pl:].strip():
                    yield doc(f"{rel}:{i}", t, -1, gen, "other", subset=subset, group=group_of(t, pl, own),
                              variant="mixed_spans", prompt_len=pl, human_span=[0, pl], ai_span=[pl, len(t)],
                              seqxgpt_label=gen)

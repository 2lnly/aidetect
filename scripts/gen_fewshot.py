"""Few-shot student imitations by small local models (evaluation only; REBUILD.md §6.4, FACTS §5, decision 004).

Raw completion without a chat template: three training-split PERSUADE essays (DAIGT human rows of corpus_essays,
split train) on one of the ten PERSUADE prompts the Kaggle test does not use, each cut at a paragraph boundary,
then "Essay 4:". Sampling: temperature uniform in [1.0, 1.6] per request, min_p 0.05, top_k 0, top_p 1.0; request
seed = seed * 1000 + i. Rejected: copies its examples (>= 25 shingles shared with one example, or > 10% of its
shingles in the examples), under 120 words, or starts/contains another essay heading. The first build used 4-bit
GGUF builds through llama.cpp; here the Hugging Face checkpoint runs in bf16 on the GPU (llama.cpp is not installed).

  .venv/bin/python -I scripts/gen_fewshot.py --model llama3.2-3b --seed 201      (one model per run; resumable)

Writes data/raw/generated/fewshot/<model>/NNN.json (committed: text, model, revision, sampling, example row ids and
sha256 of the example texts) and rejected generations to data/raw/private_gen/fewshot/<model>/ (ignored).
"""
import argparse
import datetime
import json
import os
import random
import re

from corpus import loaders
from corpus.build import read_jsonl
from corpus.corpora import path
from corpus.essays import fill_placeholders
from detector.textutil import h, sha256, shingles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = {"llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct", "granite4.1-3b": "ibm-granite/granite-4.1-3b",
          "smollm3-3b": "HuggingFaceTB/SmolLM3-3B", "qwen3.5-4b": "Qwen/Qwen3.5-4B"}
KAGGLE_TEST_PROMPTS = {'"A Cowboy Who Rode the Waves"', "Driverless cars", "Exploring Venus",
                       "Facial action coding system", "The Face on Mars"}
EXAMPLE_WORDS = 350
_HEADING = re.compile(r"(^|\n)\s*(essay\s*\d+\s*:|#+\s|title\s*:)", re.IGNORECASE)


def first_words(text, n=EXAMPLE_WORDS):
    """The essay cut at the last paragraph boundary within n words (the whole first paragraph if it is longer)."""
    pars = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    out, k = [], 0
    for p in pars:
        w = len(p.split())
        if out and k + w > n:
            break
        out.append(p)
        k += w
    return "\n\n".join(out)


def example_pool():
    """Training-split PERSUADE essays (DAIGT rows of corpus_essays) by prompt name, with their full texts."""
    rows = {r["meta"]["doc_id"]: r for r in read_jsonl(path("corpus_essays"))
            if r["meta"].get("loader") == "daigt" and r["label"] == 0 and r["split"] == "train"
            and r["meta"].get("source") == "persuade_corpus"}
    pool = {}
    for d in loaders.load("daigt"):
        if d["doc_id"] in rows:
            t = fill_placeholders(d["text"], h(d["text"][:200]))[0]
            if len(t.split()) >= 150:
                pool.setdefault(d["meta"].get("prompt_name"), []).append((rows[d["doc_id"]]["id"], t))
    return {p: sorted(v) for p, v in pool.items() if p not in KAGGLE_TEST_PROMPTS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=900)
    args = ap.parse_args()
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = MODELS[args.model]
    mdir = os.path.join(ROOT, "models", "fewshot", args.model)
    snapshot_download(repo, local_dir=mdir, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model",
                                                         "*.tiktoken", "*.jinja"])  # no pickled original/ weights
    from huggingface_hub import model_info
    rev = model_info(repo).sha  # the revision snapshot_download fetched (today's main)
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.bfloat16).to("cuda").eval()
    pool = example_pool()
    prompts = sorted(pool)
    assert len(prompts) == 10, prompts
    out_dir = os.path.join(ROOT, "data", "raw", "generated", "fewshot", args.model)
    rej_dir = os.path.join(ROOT, "data", "raw", "private_gen", "fewshot", args.model)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(rej_dir, exist_ok=True)
    for i in range(args.n):
        name = f"{i:03d}.json"
        if os.path.exists(os.path.join(out_dir, name)) or os.path.exists(os.path.join(rej_dir, name)):
            continue  # resumable: accepted and rejected generations both count as done
        req_seed = args.seed * 1000 + i
        rng = random.Random(req_seed)
        pname = prompts[i % len(prompts)]
        ex = rng.sample(pool[pname], 3)
        ex_texts = [first_words(t) for _, t in ex]
        prompt = "".join(f"Essay {k + 1}:\n{t}\n\n" for k, t in enumerate(ex_texts)) + "Essay 4:\n"
        temp = round(rng.uniform(1.0, 1.6), 3)
        torch.manual_seed(req_seed)
        enc = tok(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            g = model.generate(**enc, do_sample=True, temperature=temp, min_p=0.05, top_k=0, top_p=1.0,
                               max_new_tokens=args.max_new_tokens, pad_token_id=tok.eos_token_id)
        text = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        cut = re.search(r"\n\s*Essay\s*5\s*:", text, re.IGNORECASE)
        if cut:
            text = text[:cut.start()]
        text = text.strip()
        sh = shingles(text)
        shared_one = max((len(sh & shingles(t)) for t in ex_texts), default=0)
        union = set().union(*(shingles(t) for t in ex_texts))
        frac = len(sh & union) / max(len(sh), 1)
        reason = None
        if shared_one >= 25 or frac > 0.10:
            reason = f"copies its examples ({shared_one} shingles with one, {frac:.1%} overall)"
        elif len(text.split()) < 120:
            reason = "under 120 words"
        elif _HEADING.search(text[:200]) or re.search(r"\n\s*Essay\s*\d+\s*:", text, re.IGNORECASE):
            reason = "starts or contains another essay heading"
        doc = {"id": f"fewshot_gen:{args.model}:{i:03d}", "model": args.model, "repo": repo, "revision": rev,
               "text": text, "prompt_name": pname, "examples": [{"id": rid, "sha256": sha256(t)}
                                                                 for (rid, _), t in zip(ex, ex_texts)],
               "sampling": {"temperature": temp, "min_p": 0.05, "top_k": 0, "top_p": 1.0,
                            "max_new_tokens": args.max_new_tokens, "seed": req_seed, "dtype": "bfloat16"},
               "n_words": len(text.split()), "date": datetime.date.today().isoformat()}
        if reason:
            doc["rejected"] = reason
        d = rej_dir if reason else out_dir
        with open(os.path.join(d, name + ".tmp"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
        os.replace(os.path.join(d, name + ".tmp"), os.path.join(d, name))
        print(f"{args.model} {i:03d} {'REJECTED ' + reason if reason else 'ok'} ({len(text.split())} words, "
              f"T={temp})", flush=True)


if __name__ == "__main__":
    main()

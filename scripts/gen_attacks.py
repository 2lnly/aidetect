"""Attacked texts of the attack benchmark (decision 009).

  .venv/bin/python -I scripts/gen_attacks.py --select-base          (freeze data/processed/attack_base_ids.json)
  .venv/bin/python -I scripts/gen_attacks.py --attack typo3         (one attack per run; resumable)
  .venv/bin/python -I scripts/gen_attacks.py --manifest             (data/processed/attack_manifest.json)

Writes data/raw/attacks/<attack>.jsonl (ignored: derived from third-party text): {"id": "attack:<attack>:<base id>",
"base_id", "base_set", "label", "attack", "text", "pieces", "failed_pieces"}. AI base documents keep label 1; human
ones keep 0 under character/word/sentence attacks and become -1 (AI-rewritten human text) under LLM attacks.

LLM attacks rewrite each paragraph (paragraphs over 200 words in sentence groups of at most 200 words) with the
model's chat template (Qwen3 thinking off), temperature 0.7, top-p 0.9, bf16; an answer under 40% or over 250% of the
piece's words is retried once with another seed and otherwise replaced by the original piece (counted in
failed_pieces). DIPPER follows its reference code: "lexical = 40, order = 40 <prefix> <sent> 3 sentences </sent>"
(diversity 60/60), top-p 0.75, the previous output (last 150 words) as prefix.
"""
import argparse
import json
import os
import random
import re
import time

from corpus.attacks import ATTACKS
from corpus.corpora import ROOT
from corpus.evalsets import load_set
from detector.chunking import sentence_spans
from detector.textutil import h, sha256

OUT = os.path.join(ROOT, "data", "raw", "attacks")
BASE = os.path.join(ROOT, "data", "processed", "attack_base_ids.json")
MANIFEST = os.path.join(ROOT, "data", "processed", "attack_manifest.json")
B_R3 = "4f854e83055de7b9"
M = os.path.join(ROOT, "models")

PARA = ("Paraphrase the following text. Keep its meaning, its level of detail and about the same length. Reply with "
        "the paraphrased text only.\n\n{text}")
HUMANIZE = ("Rewrite the following text so that it reads as if a person wrote it, not an AI: vary the sentence length, "
            "use plain everyday words, allow a little informality, and avoid phrases typical of AI assistants. Keep "
            "the meaning and about the same length. Reply with the rewritten text only.\n\n{text}")
TO_DE = "Translate the following text into German. Reply with the translation only.\n\n{text}"
TO_EN = "Translate the following text into English. Reply with the translation only.\n\n{text}"
LLM = {
    "para_qwen4b": {"model": os.path.join(M, "qwen3-4b"), "steps": [PARA], "on": ("ai", "human")},
    "para_qwen4b_x3": {"model": os.path.join(M, "qwen3-4b"), "steps": [PARA, PARA], "on": ("ai",),
                       "from": "para_qwen4b"},  # rounds 2 and 3 on round 1 = para_qwen4b
    "para_llama3b": {"model": os.path.join(M, "attack", "llama-3.2-3b-instruct"), "steps": [PARA], "on": ("ai",)},
    "humanize_mistral7b": {"model": os.path.join(M, "attack", "mistral-7b-instruct-v0.3"), "steps": [HUMANIZE],
                           "on": ("ai", "human")},
    "backtrans_phi4": {"model": os.path.join(M, "attack", "phi-4-mini-instruct"), "steps": [TO_DE, TO_EN],
                       "on": ("ai",), "check_last_only": True},
}
STRATA = {  # (set, label): (how to pick the stratum key, per stratum or None for all, total cap)
    ("bench2026", 1): (lambda m: m["generator"], 25, None),
    ("slop", 1): (lambda m: m["generator"] if m["subset"].startswith("ai-essay-") else None, 25, None),
    ("humdet", 1): (lambda m: m["subset"] if m["subset"] in ("gpt-4o", "claude", "o1-pro") else None, None, None),
    ("asap_claude", 1): (lambda m: "all", None, None),
    ("bench2026", 0): (lambda m: "all", None, 150),
    ("slop", 0): (lambda m: "all" if m["subset"].startswith("human-essay-") else None, None, 100),
    ("humdet", 0): (lambda m: m["subset"] if m["subset"] in ("gpt-4o", "claude", "o1-pro") else None, None, None),
    ("asap_human", 0): (lambda m: "all", None, 60),
}


# ------------------------------------------------------------------------------------------------------ base docs
def select_base():
    ids = []
    for (s, lab), (key, per, cap) in STRATA.items():
        scored = json.load(open(os.path.join(ROOT, "results", "docs_eval", f"{s}__{B_R3}.json")))["docs"]
        groups = {}
        for i, _, m in load_set(s):
            k = key(m)
            if m["label"] != lab or k is None or scored.get(i, {}).get("logit") is None:
                continue
            groups.setdefault(k, []).append(i)
        picked = []
        for k in sorted(groups):
            g = sorted(groups[k], key=lambda i: (h(i), i))
            picked += g[:per] if per else g
        picked = sorted(picked, key=lambda i: (h(i), i))[:cap] if cap else picked
        ids += [{"id": i, "set": s, "label": lab} for i in picked]
        print(s, lab, len(picked), flush=True)
    if os.path.exists(BASE):
        if json.load(open(BASE)) != ids:
            raise SystemExit("base selection differs from the frozen attack_base_ids.json")
        print("base ids match the frozen list")
    else:
        json.dump(ids, open(BASE, "w"), indent=0)
    print("base", len(ids), sum(r["label"] == 1 for r in ids), "AI")


def base_docs():
    want = json.load(open(BASE))
    texts = {}
    for s in sorted({r["set"] for r in want}):
        texts.update({i: t for i, t, _ in load_set(s)})
    return [{**r, "text": texts[r["id"]]} for r in want]


# ------------------------------------------------------------------------------------------------------ io
def path(attack):
    return os.path.join(OUT, f"{attack}.jsonl")


def done_ids(attack):
    if not os.path.exists(path(attack)):
        return {}
    out = {}
    for line in open(path(attack), encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["base_id"]] = r
    return out


def append(attack, recs):
    os.makedirs(OUT, exist_ok=True)
    with open(path(attack), "a", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def record(attack, b, text, label, pieces=0, failed=0):
    return {"id": f"attack:{attack}:{b['id']}", "base_id": b["id"], "base_set": b["set"], "label": label,
            "attack": attack, "text": text, "pieces": pieces, "failed_pieces": failed}


# ------------------------------------------------------------------------------------------------------ pieces
def pieces(text, max_words=200):
    """[[piece, ...] per paragraph]: paragraphs, long ones cut into sentence groups of at most max_words words."""
    out = []
    for para in re.split(r"\n\s*\n", text.strip()):
        if not para.strip():
            continue
        if len(para.split()) <= max_words:
            out.append([para.strip()])
            continue
        group, n, cur = [], 0, []
        for s, e, _ in sentence_spans(para):
            w = len(para[s:e].split())
            if cur and n + w > max_words:
                group.append(" ".join(cur))
                cur, n = [], 0
            cur.append(para[s:e])
            n += w
        if cur:
            group.append(" ".join(cur))
        out.append(group)
    return out


def assemble(paras):
    return "\n\n".join(" ".join(p) for p in paras)


_WRAP = re.compile(r"^\s*(?:sure[,!.]?\s*|certainly[,!.]?\s*)?(?:here(?:'s| is| are)|below is)[^\n]*?:\s*\n+", re.I)
_LABEL = re.compile(r"^(?:\*\*)?(?:paraphrased|rewritten|revised|translated|translation|german|english|deutsch)"
                    r"(?: text| version| translation)?(?:\*\*)?:\s*", re.I)
_TAIL = re.compile(r"\n+\s*(?:\(?\s*note\b|i (?:have|kept|made|tried|changed)\b|this (?:version|rewrite|paraphrase)\b)"
                   r"[\s\S]*$", re.I)


def clean(out):
    t = out.strip()
    t = _WRAP.sub("", t)
    t = _LABEL.sub("", t)
    t = _TAIL.sub("", t)
    if len(t) >= 2 and t[0] == t[-1] == '"' and '"' not in t[1:-1]:
        t = t[1:-1]
    return t.strip()


def ok(out, src):
    a, b = len(out.split()), len(src.split())
    return 0.4 * b <= a <= 2.5 * b


# ------------------------------------------------------------------------------------------------------ LLM
class Chat:
    def __init__(self, model_dir, batch=32):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda").eval()
        self.batch = batch

    def prompt(self, text):
        msgs = [{"role": "user", "content": text}]
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

    def run(self, prompts, seed):
        """Completions of the prompts (in order), batched by length."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        for b0 in range(0, len(order), self.batch):
            idx = order[b0:b0 + self.batch]
            enc = self.tok([self.prompt(prompts[i]) for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
            n_in = int(enc["attention_mask"].sum(1).max())
            self.torch.manual_seed(seed + b0)
            with self.torch.inference_mode():
                gen = self.model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.9, top_k=0,
                                          max_new_tokens=min(1400, int(1.6 * n_in) + 64),
                                          pad_token_id=self.tok.pad_token_id)
            for j, i in enumerate(idx):
                out[i] = self.tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out


def rewrite_pieces(chat, flat, steps, seed, check_last_only=False):
    """flat: list of piece texts; each goes through the prompt steps in turn. Returns (outputs, failed flags)."""
    cur = list(flat)
    for k, step in enumerate(steps):
        res = [clean(x) for x in chat.run([step.format(text=t) for t in cur], seed + 1000 * k)]
        check = (k == len(steps) - 1) or not check_last_only
        bad = [i for i, (r, s) in enumerate(zip(res, cur)) if check and not ok(r, s)]
        if bad:
            retry = [clean(x) for x in chat.run([step.format(text=cur[i]) for i in bad], seed + 1000 * k + 7)]
            for i, r in zip(bad, retry):
                res[i] = r
        cur = res
    failed = [not ok(o, s) for o, s in zip(cur, flat)]
    return [s if f else o for o, s, f in zip(cur, flat, failed)], failed


def run_llm(attack, docs):
    spec = LLM[attack]
    have = done_ids(attack)
    todo = [d for d in docs if d["id"] not in have and ("ai" if d["label"] == 1 else "human") in spec["on"]]
    if spec.get("from"):
        src = done_ids(spec["from"])
        missing = [d["id"] for d in todo if d["id"] not in src]
        if missing:
            raise SystemExit(f"{len(missing)} documents lack {spec['from']}: run it first")
        todo = [{**d, "text": src[d["id"]]["text"]} for d in todo]
    print(f"{attack}: {len(todo)} documents to rewrite", flush=True)
    if not todo:
        return
    chat = Chat(spec["model"])
    t0 = time.time()
    for c0 in range(0, len(todo), 64):
        part = todo[c0:c0 + 64]
        struct = [pieces(d["text"]) for d in part]
        flat = [p for s in struct for para in s for p in para]
        outs, failed = rewrite_pieces(chat, flat, spec["steps"], seed=h(attack) % 100000 + c0,
                                      check_last_only=spec.get("check_last_only", False))
        k, recs = 0, []
        for d, s in zip(part, struct):
            n = sum(len(p) for p in s)
            new = [[None] * len(p) for p in s]
            f = 0
            for a, para in enumerate(s):
                for b in range(len(para)):
                    new[a][b] = outs[k]
                    f += failed[k]
                    k += 1
            recs.append(record(attack, d, assemble(new), 1 if d["label"] == 1 else -1, n, f))
        append(attack, recs)
        print(f"  {attack} {c0 + len(part)}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------------ DIPPER
def run_dipper(docs, batch=24, lex=60, order=60):
    import torch
    from transformers import T5ForConditionalGeneration, T5Tokenizer
    have = done_ids("dipper")
    todo = [d for d in docs if d["id"] not in have and d["label"] == 1]
    print(f"dipper: {len(todo)} documents", flush=True)
    if not todo:
        return
    tok = T5Tokenizer.from_pretrained(os.path.join(M, "attack", "t5-v1_1-xxl-tokenizer"))
    model = T5ForConditionalGeneration.from_pretrained(os.path.join(M, "attack", "dipper-paraphraser-xxl"),
                                                       dtype=torch.bfloat16).to("cuda").eval()
    t0 = time.time()
    for c0 in range(0, len(todo), 96):
        part = todo[c0:c0 + 96]
        # per document: windows of 3 sentences, paragraph by paragraph
        wins = []
        for d in part:
            w = []
            for a, para in enumerate(re.split(r"\n\s*\n", d["text"].strip())):
                sents = [" ".join(para[s:e].split()) for s, e, _ in sentence_spans(para)]
                w += [(a, " ".join(sents[i:i + 3])) for i in range(0, len(sents), 3)]
            wins.append(w)
        outs = [[] for _ in part]
        step = 0
        while True:
            act = [j for j, w in enumerate(wins) if step < len(w)]
            if not act:
                break
            for b0 in range(0, len(act), batch):
                js = act[b0:b0 + batch]
                inputs = []
                for j in js:
                    prefix = " ".join(" ".join(o for _, o in outs[j]).split()[-150:])
                    s = f"lexical = {100 - lex}, order = {100 - order}"
                    inputs.append(s + (f" {prefix}" if prefix else "") + f" <sent> {wins[j][step][1]} </sent>")
                enc = tok(inputs, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
                torch.manual_seed(h("dipper") % 100000 + c0 + step * 1000 + b0)
                with torch.inference_mode():
                    gen = model.generate(**enc, do_sample=True, top_p=0.75, top_k=0, max_length=512)
                for j, g in zip(js, tok.batch_decode(gen, skip_special_tokens=True)):
                    outs[j].append((wins[j][step][0], g.strip()))
            step += 1
        recs = []
        for d, w, o in zip(part, wins, outs):
            paras = {}
            failed = 0
            for (a, src), (_, out) in zip(w, o):
                if not ok(out, src):
                    out, failed = src, failed + 1
                paras.setdefault(a, []).append(out)
            recs.append(record("dipper", d, "\n\n".join(" ".join(paras[a]) for a in sorted(paras)), 1, len(w), failed))
        append("dipper", recs)
        print(f"  dipper {c0 + len(part)}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------------ main
def run_simple(attack, docs):
    have = done_ids(attack)
    recs = [record(attack, d, ATTACKS[attack](d["text"], random.Random(h(f"{attack}:{d['id']}"))), d["label"])
            for d in docs if d["id"] not in have]
    append(attack, recs)
    print(f"{attack}: {len(recs)} documents written", flush=True)


def manifest():
    out = {}
    for p in sorted(os.listdir(OUT)):
        if p.endswith(".jsonl"):
            for line in open(os.path.join(OUT, p), encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = {"sha256": sha256(r["text"]), "label": r["label"], "pieces": r["pieces"],
                                    "failed_pieces": r["failed_pieces"]}
    json.dump(out, open(MANIFEST, "w"), indent=0, sort_keys=True)
    print(f"manifest: {len(out)} attacked documents")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-base", action="store_true")
    ap.add_argument("--attack", default=None)
    ap.add_argument("--manifest", action="store_true")
    args = ap.parse_args()
    if args.select_base:
        select_base()
    if args.attack:
        docs = base_docs()
        if args.attack in ATTACKS:
            run_simple(args.attack, docs)
        elif args.attack == "dipper":
            run_dipper(docs)
        else:
            run_llm(args.attack, docs)
    if args.manifest:
        manifest()


if __name__ == "__main__":
    main()

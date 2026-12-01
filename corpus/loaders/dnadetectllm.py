"""DNA-DetectLLM (Zhu et al., NeurIPS 2025), github.com/Xiaoweizhu57/DNA-DetectLLM, `Data/`.

Collected data: 1,600 human texts each from XSum (news), WritingPrompts (stories) and arXiv (abstracts), and for every
human item one output each of GPT-4 Turbo, Gemini-2.0 Flash and Claude-3.7 Sonnet. The machine files hold 4,800 texts
index-aligned with xsum_human + wp_human + arxiv_human (in that order), so group = "<task>:<index>".
Text_attack: for each model 1,200 attacked outputs (the first 400 items of each task: machine indices 0-399,
1600-1999, 3200-3599) under character/word deletion, insertion, replacement (variant "attack") and DIPPER paraphrase
(variant "paraphrased"). Verified by word overlap (median Jaccard >0.97 for delete/insert/replace, ~0.4 for dipper vs
~0.09 for misaligned pairs).
M4 / DetectRL / RealDet: 1,000 human + 1,000 machine texts re-sampled from those public benchmarks (generators,
domains and pairing not given); kept as separate subsets with generator "unknown" and meta benchmark_resample.
Licence: README says "released for academic research purposes only" (no LICENSE file).
"""
import os

from corpus.loaders._util import doc, read_json

SOURCE = "frontier/Xiaoweizhu57_DNA-DetectLLM"
CORPUS_SOURCE = "frontier"
FAMILY = "frontier:Xiaoweizhu57"

TASKS = [("xsum", "news"), ("wp", "story"), ("arxiv", "abstract")]  # order of the 4,800 machine texts
N_PER_TASK = 1600
N_ATTACK_PER_TASK = 400
MODELS = {"GPT4": "gpt-4-turbo", "Gemini": "gemini-2.0-flash", "Claude": "claude-3.7-sonnet"}  # README names
ATTACKS = {"delete": "attack", "insert": "attack", "replace": "attack", "dipper": "paraphrased"}
BENCH = [("M4", "M4/M4_{}_test.json"),
         ("DetectRL_multidomain", "DetectRL/DetectRL_multidomain_{}_test.json"),
         ("DetectRL_multillm", "DetectRL/DetectRL_multillm_{}_test.json"),
         ("RealDet", "RealDet/RealDet_{}_test.json")]


def _texts(path, key):
    x = read_json(path)
    if set(x) != {key}:
        raise ValueError(f"{path}: expected only key {key!r}, got {sorted(x)}")
    return x[key]


def _prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def load(path):
    data = os.path.join(path, "Data")
    col = os.path.join(data, "Collected data")
    human = []
    for task, domain in TASKS:
        texts = _texts(os.path.join(col, f"{task}_human.json"), "human_text")
        if len(texts) != N_PER_TASK:
            raise ValueError(f"{task}_human.json has {len(texts)} texts")
        for i, t in enumerate(texts):
            human.append((task, domain, i, t))
            yield doc(f"collected/{task}_human/{i}", t, 0, "human", domain, subset=f"{task}_human",
                      group=f"{task}:{i}", task=task, item_index=i)
    for fm, gen in MODELS.items():
        texts = _texts(os.path.join(col, f"{fm}_machine_test.json"), "machine_text")
        if len(texts) != len(human):
            raise ValueError(f"{fm}_machine_test.json has {len(texts)} texts, expected {len(human)}")
        for j, t in enumerate(texts):
            task, domain, i, h = human[j]
            yield doc(f"collected/{fm}/{j}", t, 1, gen, domain, subset=f"{fm}_machine_test", group=f"{task}:{i}",
                      model_raw=fm, task=task, item_index=i,
                      human_prefix_chars=_prefix_len(h.strip(), t.strip()))
    for fm, gen in MODELS.items():
        for att, variant in ATTACKS.items():
            fn = f"{fm}_machine_test_{att}.json"
            texts = _texts(os.path.join(data, "Text_attack", fn), "machine_text")
            if len(texts) != N_ATTACK_PER_TASK * len(TASKS):
                raise ValueError(f"{fn} has {len(texts)} texts")
            for k, t in enumerate(texts):
                ti, i = divmod(k, N_ATTACK_PER_TASK)
                task, domain = TASKS[ti]
                yield doc(f"attack/{fm}_{att}/{k}", t, 1, gen, domain, subset=fn[:-5], group=f"{task}:{i}",
                          variant=variant, model_raw=fm, task=task, item_index=i, attack=att,
                          original_doc_id=f"collected/{fm}/{ti * N_PER_TASK + i}")
    for name, pat in BENCH:
        for kind, key, label in (("human", "human_text", 0), ("machine", "machine_text", 1)):
            fn = pat.format(kind)
            for k, t in enumerate(_texts(os.path.join(data, fn), key)):
                yield doc(f"bench/{name}_{kind}/{k}", t, label, "human" if label == 0 else "unknown", "other",
                          subset=os.path.basename(fn)[:-5], group=None, benchmark_resample=name.split("_")[0])

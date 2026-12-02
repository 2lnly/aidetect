"""Evaluation-only document sets (REBUILD.md §6.6, FACTS §2.6, decision 003 §8).

Each set is written to data/processed/eval_<set>.jsonl (ignored: it holds the texts) and its ids are frozen in
data/processed/eval_<set>_ids.json (committed) the first time it is built. `load_set(name)` yields
(id, text, meta) in frozen order and refuses to run when the file no longer matches the frozen ids.
Rows: {"id", "text", "label" (0, 1, -1), "meta": {...}}.
"""
import json
import os
import re
from collections import Counter

from corpus import loaders
from corpus.build import read_jsonl, write_jsonl
from corpus.corpora import PROCESSED, existing
from corpus.essays import fill_placeholders
from detector.textutil import Index, h, shingles

ESSAY_INDEX_SOURCES = ("LLM-AI-Generated-Text-Detection", "OUTFOX", "ELLIPSE-Corpus",
                       "Assessing-LLM-Text-Detection-in-Educational-Contexts", "chatgpt-student-essay-study")


def set_path(name):
    return os.path.join(PROCESSED, f"eval_{name}.jsonl")


def ids_path(name):
    return os.path.join(PROCESSED, f"eval_{name}_ids.json")


def write_set(name, rows):
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids), f"{name}: duplicate ids"
    write_jsonl(set_path(name), rows)
    if os.path.exists(ids_path(name)):
        frozen = json.load(open(ids_path(name)))
        if frozen != ids:
            raise RuntimeError(f"eval set {name}: rebuilt ids differ from the frozen list ({len(frozen)} frozen, "
                               f"{len(ids)} now, {len(set(frozen) ^ set(ids))} different)")
    else:
        json.dump(ids, open(ids_path(name), "w"), indent=0)
    return rows


def load_set(name):
    frozen = json.load(open(ids_path(name)))
    rows = {r["id"]: r for r in read_jsonl(set_path(name))}
    missing = [i for i in frozen if i not in rows]
    if missing:
        raise RuntimeError(f"eval set {name}: {len(missing)} frozen ids missing from {set_path(name)}")
    for i in frozen:
        r = rows[i]
        yield i, r["text"], {**r.get("meta", {}), "label": r["label"]}


def corpus_index(min_shared, sources=None):
    """Shingle index over the rows of every existing corpus (optionally only rows of some sources)."""
    idx, split = Index(min_shared=min_shared), {}
    for p in existing():
        for r in read_jsonl(p):
            if sources is None or r["source"] in sources:
                idx.add(r["id"], r["text"])
                split[r["id"]] = r["split"]
    return idx, split


def _filled(d):
    return fill_placeholders(d["text"], h(d["text"][:200]))[0]


# ------------------------------------------------------------------------------------------------ essay sets
def build_persuade(n=1000):
    """1,000 PERSUADE 2.0 human essays from the DAIGT copy (source persuade_corpus), >= 150 words, in
    crc32(text[:300]) order, rejected at >= 3 shared shingles with a row of the indexed essay datasets."""
    idx, _ = corpus_index(3, ESSAY_INDEX_SOURCES)
    cands = [d for d in loaders.load("daigt") if d["label"] == 0 and d["meta"].get("source") == "persuade_corpus"]
    cands.sort(key=lambda d: (h(d["text"][:300]), d["doc_id"]))
    rows, rej = [], Counter()
    for d in cands:
        if len(rows) >= n:
            break
        t = _filled(d)
        if len(t.split()) < 150:
            rej["under 150 words"] += 1
            continue
        if idx.hits(t):
            rej["shares >= 3 shingles with an essay-dataset row"] += 1
            continue
        rows.append({"id": f"persuade:{d['doc_id']}", "text": t, "label": 0,
                     "meta": {"prompt_name": d["meta"].get("prompt_name"), "doc_id": d["doc_id"]}})
    print("persuade", len(rows), dict(rej))
    return write_set("persuade", rows)


def build_ellipse(n=600):
    """600 ELLIPSE essays (train and test files) by the same rule."""
    idx, _ = corpus_index(3, ESSAY_INDEX_SOURCES)
    cands = sorted(loaders.load("ellipse"), key=lambda d: (h(d["text"][:300]), d["doc_id"]))
    rows, rej = [], Counter()
    for d in cands:
        if len(rows) >= n:
            break
        t = _filled(d)
        if len(t.split()) < 150:
            rej["under 150 words"] += 1
            continue
        if idx.hits(t):
            rej["shares >= 3 shingles with an essay-dataset row"] += 1
            continue
        rows.append({"id": f"ellipse:{d['doc_id']}", "text": t, "label": 0,
                     "meta": {"subset": d["subset"], "text_id_kaggle": d["meta"].get("text_id_kaggle"),
                              "grade": d["meta"].get("grade"), "doc_id": d["doc_id"]}})
    print("ellipse", len(rows), dict(rej))
    return write_set("ellipse", rows)


def build_kaggle(n_human=1500):
    """The released Kaggle test essays: every AI essay and 1,500 human ones (crc32(text[:300]) order); an essay is
    excluded when any corpus row has >= 50% of its 8-word shingles in it."""
    rows_sh = []
    for p in existing():
        for r in read_jsonl(p):
            s = shingles(r["text"])
            if s:
                rows_sh.append(s)
    post = {}
    for i, s in enumerate(rows_sh):
        for x in s:
            post.setdefault(x, []).append(i)
    docs = [d for d in loaders.load("kaggle_test") if d["subset"] == "test"]
    hum = sorted((d for d in docs if d["label"] == 0), key=lambda d: (h(d["text"][:300]), d["doc_id"]))
    ai = sorted((d for d in docs if d["label"] == 1), key=lambda d: (h(d["text"][:300]), d["doc_id"]))

    def excluded(t):
        es = shingles(t)
        cnt = Counter()
        for x in es:
            for i in post.get(x, ()):
                cnt[i] += 1
        return any(c >= 0.5 * len(rows_sh[i]) for i, c in cnt.items())

    rows, rej = [], Counter()
    for group, cap in ((ai, 10 ** 9), (hum, n_human)):
        k = 0
        for d in group:
            if k >= cap:
                break
            t = _filled(d)
            if excluded(t):
                rej[f"label {d['label']}: a corpus row has >= 50% of its shingles in it"] += 1
                continue
            k += 1
            rows.append({"id": f"kaggle:{d['doc_id']}", "text": t, "label": d["label"],
                         "meta": {"generator": d["generator"], "prompt_name": d["meta"].get("prompt_name"),
                                  "doc_id": d["doc_id"]}})
    print("kaggle", Counter(r["label"] for r in rows), dict(rej))
    return write_set("kaggle", rows)


def build_asap_human(per_set=250):
    """ASAP-AES sets 1, 2, 7, 8, 250 per set in crc32(essay_id) order, Liang et al.'s 88 Hewlett essays excluded
    (>= 10 shared shingles with one of them), @-tags filled."""
    liang = Index(min_shared=10)
    for d in loaders.load("liang_bias"):
        if d["label"] == 0 and re.search(r"hewlett|8th|us", (d["subset"] + json.dumps(d["meta"])).lower()):
            liang.add(d["doc_id"], d["text"])
    rows, rej = [], Counter()
    docs = [d for d in loaders.load("asap") if d["meta"].get("essay_set") in (1, 2, 7, 8, "1", "2", "7", "8")]
    for s in ("1", "2", "7", "8"):
        cands = sorted((d for d in docs if str(d["meta"]["essay_set"]) == s),
                       key=lambda d: (h(str(d["meta"]["essay_id"])), d["doc_id"]))
        k = 0
        for d in cands:
            if k >= per_set:
                break
            if liang.hits(d["text"]):
                rej["one of Liang et al.'s Hewlett essays"] += 1
                continue
            k += 1
            rows.append({"id": f"asap:{d['doc_id']}", "text": _filled(d), "label": 0,
                         "meta": {"essay_set": int(s), "essay_id": str(d["meta"]["essay_id"]),
                                  "grade": d["meta"].get("grade")}})
    print("asap_human", len(rows), dict(rej))
    return write_set("asap_human", rows)


# ------------------------------------------------------------------------------------------ benchmark sets
def _all(loader, prefix, keep=lambda d: True):
    rows = []
    for d in loaders.load(loader):
        if d["lang"] != "en" or not keep(d):
            continue
        rows.append({"id": f"{prefix}:{d['doc_id']}", "text": d["text"], "label": d["label"],
                     "meta": {"generator": d["generator"], "subset": d["subset"], "variant": d["variant"],
                              "group": d["group"], **{k: v for k, v in d["meta"].items() if k != "text"}}})
    print(prefix, len(rows), dict(Counter(r["label"] for r in rows)))
    return rows


def build_slop():
    return write_set("slop", _all("slopbench", "slop", lambda d: d["domain"] == "essay"))


def build_bias():
    return write_set("bias", _all("liang_bias", "bias"))


def build_humdet():
    return write_set("humdet", _all("russell", "humdet"))


def build_bench2026():
    return write_set("bench2026", _all("bench2026", "bench2026"))


def build_gedecmp():
    return write_set("gedecmp", _all("gede", "gedecmp", lambda d: bool(d["meta"].get("in_mixed_dataset"))))


def build_ib():
    """Public IB documents (anonymised; evaluation only): pre-ChatGPT ones (ground truth human) and post-2022 ones
    (authorship unknown, reported separately)."""
    import glob
    root = os.path.join(os.path.dirname(PROCESSED), "raw", "ib", "docs")
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "ib_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        # label -2: authorship unknown (post-2022 documents are reported, never used as ground truth)
        rows.append({"id": d["id"], "text": d["text"], "label": 0 if d.get("pre_chatgpt") else -2,
                     "meta": {k: d.get(k) for k in ("doc_type", "subject", "year", "pre_chatgpt", "evidence_date")}})
    print("ib", len(rows), dict(Counter(r["meta"]["pre_chatgpt"] for r in rows)))
    return write_set("ib", rows)


# ---------------------------------------------------------------------------------------- generated sets (M3)
def _gen_rows(prefix, batches_pred, label=1):
    from corpus.gen import document_text, load_generated
    rows = []
    for d in load_generated():
        if not batches_pred(d["batch"]):
            continue
        text, steps = document_text(d["text"], d["id"])
        rows.append({"id": d["id"], "text": text, "label": label,
                     "meta": {"generator": d["model"], "batch": d["batch"], "genre": d.get("genre"),
                              "style": d.get("style"), "doc_steps": steps}})
    print(prefix, len(rows), dict(Counter(r["meta"]["generator"] for r in rows)))
    return rows


def build_fullia():
    return write_set("fullia", _gen_rows("fullia", lambda b: b.startswith("fullia_")))


def build_own():
    return write_set("own", _gen_rows("own", lambda b: b.startswith("own_set")))


def build_asap_claude():
    return write_set("asap_claude", _gen_rows("asap_claude", lambda b: b.startswith("asap_")))


def build_fewshot():
    """Accepted few-shot imitations (data/raw/generated/fewshot/<model>/NNN.json), all AI."""
    import glob
    root = os.path.join(os.path.dirname(PROCESSED), "raw", "generated", "fewshot")
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "*", "[0-9][0-9][0-9].json"))):
        d = json.load(open(p, encoding="utf-8"))
        rows.append({"id": d["id"], "text": d["text"], "label": 1,
                     "meta": {"generator": d["model"], "prompt_name": d.get("prompt_name"),
                              "temperature": d["sampling"]["temperature"]}})
    print("fewshot", len(rows), dict(Counter(r["meta"]["generator"] for r in rows)))
    return write_set("fewshot", rows)


def build_mixed():
    """Human essays polished by Claude (private batches polish_*): the mixed class, evaluation only."""
    import glob
    from corpus.gen import document_text
    root = os.path.join(os.path.dirname(PROCESSED), "raw", "private_gen")
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "polish_*", "[0-9][0-9][0-9].json"))):
        d = json.load(open(p, encoding="utf-8"))
        text, steps = document_text(d["text"], d["id"])
        rows.append({"id": d["id"], "text": text, "label": -1,
                     "meta": {"generator": d["model"], "batch": d["batch"], "doc_steps": steps}})
    print("mixed", len(rows))
    return write_set("mixed", rows)


def build_splice():
    """The splice set (scripts/build_essays.py writes splice_eval.jsonl) in the evaluation-set format."""
    rows = [{"id": r["id"], "text": r["text"], "label": -1,
             "meta": {"ai_spans": r["meta"]["ai_spans"], "generator": r["generator"], "subset": "splice"}}
            for r in read_jsonl(os.path.join(PROCESSED, "splice_eval.jsonl"))]
    print("splice", len(rows))
    return write_set("splice", rows)


def _one_per_writer(docs, key, min_words=150):
    """Docs of at least min_words whitespace tokens in h(doc_id) order, keeping the first per writer key (None: no
    writer id, every doc kept)."""
    seen, out = set(), []
    for d in sorted(docs, key=lambda d: (h(d["doc_id"]), d["doc_id"])):
        if len(d["text"].split()) < min_words:
            continue
        w = key(d)
        if w is not None:
            if w in seen:
                continue
            seen.add(w)
        out.append(d)
    return out


def build_wi(per_level=300):
    """Decision 008: Write & Improve learners (levels A, B, C; up to 300 each) and LOCNESS native essays."""
    docs = list(loaders.load("wi_locness"))
    rows = []
    for level in ("A", "B", "C", "N"):
        cand = _one_per_writer([d for d in docs if d["meta"]["level"] == level], lambda d: d["meta"].get("userid"))
        for d in cand[:per_level] if level != "N" else cand:
            rows.append({"id": f"wi:{d['doc_id']}", "text": d["text"], "label": 0,
                         "meta": {"level": level, "cefr": d["meta"].get("cefr"), "corpus": d["meta"]["corpus"],
                                  "split": d["meta"]["split"]}})
    print("wi", len(rows), dict(Counter(r["meta"]["level"] for r in rows)))
    return write_set("wi", rows)


def build_fce(n=500):
    """Decision 008: FCE exam answers (2000-2001), one per candidate, 500."""
    cand = _one_per_writer(list(loaders.load("fce")), lambda d: d["group"])
    rows = [{"id": f"fce:{d['doc_id']}", "text": d["text"], "label": 0,
             "meta": {"split": d["subset"], "question": d["meta"].get("question"), "age": d["meta"].get("age"),
                      "l1": d["meta"].get("l1")}} for d in cand[:n]]
    print("fce", len(rows), dict(Counter(r["meta"]["split"] for r in rows)))
    return write_set("fce", rows)


ATTACK_ORDER = ("homoglyph", "zerowidth", "typo3", "typo8", "synonym15", "synonym30", "articles", "shuffle",
                "para_qwen4b", "para_qwen4b_x3", "para_llama3b", "humanize_mistral7b", "backtrans_phi4", "dipper")
ATTACK_SCOPE = {"para_qwen4b_x3": (1,), "para_llama3b": (1,), "backtrans_phi4": (1,), "dipper": (1,)}  # AI only


def build_attack():
    """Decision 009: the unmodified base documents (attack "none") and every attacked version from
    data/raw/attacks/<attack>.jsonl (scripts/gen_attacks.py); refuses to build while an attack is incomplete."""
    base = json.load(open(os.path.join(PROCESSED, "attack_base_ids.json")))
    texts, metas = {}, {}
    for s in sorted({r["set"] for r in base}):
        for i, t, m in load_set(s):
            texts[i], metas[i] = t, m
    rows = [{"id": f"attack:none:{r['id']}", "text": texts[r["id"]], "label": r["label"],
             "meta": {"attack": "none", "base_id": r["id"], "base_set": r["set"],
                      "generator": metas[r["id"]].get("generator")}} for r in base]
    raw = os.path.join(os.path.dirname(PROCESSED), "raw", "attacks")
    for a in ATTACK_ORDER:
        recs = {}
        for line in open(os.path.join(raw, f"{a}.jsonl"), encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                recs[r["base_id"]] = r
        want = [r for r in base if r["label"] in ATTACK_SCOPE.get(a, (0, 1))]
        missing = [r["id"] for r in want if r["id"] not in recs]
        if missing:
            raise SystemExit(f"attack {a}: {len(missing)} base documents missing")
        for r in want:
            x = recs[r["id"]]
            rows.append({"id": x["id"], "text": x["text"], "label": x["label"],
                         "meta": {"attack": a, "base_id": r["id"], "base_set": r["set"],
                                  "generator": metas[r["id"]].get("generator"), "failed_pieces": x["failed_pieces"],
                                  "pieces": x["pieces"]}})
    print("attack", len(rows), dict(Counter(r["meta"]["attack"] for r in rows)))
    return write_set("attack", rows)


BUILDERS = {"persuade": build_persuade, "ellipse": build_ellipse, "kaggle": build_kaggle, "asap_human": build_asap_human,
            "slop": build_slop, "bias": build_bias, "humdet": build_humdet, "bench2026": build_bench2026,
            "gedecmp": build_gedecmp, "ib": build_ib, "fullia": build_fullia, "own": build_own,
            "asap_claude": build_asap_claude, "fewshot": build_fewshot, "mixed": build_mixed,
            "splice": build_splice, "wi": build_wi, "fce": build_fce,
            "attack": build_attack}

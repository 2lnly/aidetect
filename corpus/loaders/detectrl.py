"""DetectRL (Wu et al., NeurIPS 2024 D&B): https://github.com/NLP2CT/DetectRL.

Benchmark/Original_Dataset/{arxiv,xsum,writing_prompt,yelp_review}_2800.json hold every generated text: one record
per human document (arxiv "abstract", xsum "document", writing_prompt "story", yelp_review "content"; 700 records
per LLM: ChatGPT, Claude-instant, Google-PaLM, Llama-2-70b in "llm_type") with the LLM text and all attacked
versions as fields. Every text in Benchmark/Benchmark_Data (and its copies in Benchmark/Tasks) except the data-mixing
texts is one of these fields (checked), so documents are read from the originals, one per record field:
  human field                         -> label 0
  direct_prompt                       -> label 1, plain
  prompt_few_shot, prompt_SICO        -> label 1, variant "attack" (prompt attacks)
  paraphrase_{polish,back_translation,dipper}_llm -> label 1, variant "paraphrased" (polish by the same LLM;
                                         back-translation en->zh->en with Google Translate; DIPPER)
  adversarial_{character,word,character_word}_llm -> label 1, variant "attack" (TextAttack DeepWordBug /
                                         TextFooler / TextBugger; "perturbation_*" in the benchmark files)
  paraphrase_polish_human             -> label -1, "polished" (human text polished by the record's LLM)
  paraphrase_dipper_human             -> label -1, "paraphrased", generator "dipper"
  paraphrase_back_translation_human   -> label -1, "translated", generator "google-translate"
  adversarial_*_human                 -> label 0, variant "attack" (typos / synonym swaps / homoglyphs on human text)
meta["attack"] names the attack; attacked texts identical to their source are skipped (no-op attacks).
subset = f"{domain}/{field}" (the benchmark setting); meta["detectrl_test_sets"] lists the Benchmark_Data *_test
files that contain the text (the official test splits).
Data mixing (Benchmark_Data/Data_Mixing*, not in the originals): texts made by swapping ~25% of the sentences of
the human text for sentences of the same record's LLM text ("human_centered", DetectRL label human) or vice versa
("llm_centered", label llm, also over attacked LLM texts in data_mixing_attacks) -> label -1, variant
"mixed_spans", subset f"data_mixing/{kind}", meta detectrl_files. Their record is recovered by matching their
sentences to the human texts. multi_llm_mixing / multi_human_mixing contain no mixed texts (only direct_prompt and
human texts; the two folders' copies are identical).
Skipped: Benchmark/Tasks (byte-identical copies of Benchmark_Data files), Varying_Length (sentence windows cut from
the same texts), the generation prompts (title/summary/story_prompt/start/icl_prompt), and code.
group = f"{domain}:{id}" for every text derived from one record.
Text repairs (counted in meta["text_repairs"]): DetectRL deleted every newline without inserting a space, which
glues sentences ("said.The", in human and LLM texts alike) and, in the hard-wrapped arXiv abstracts, adjacent words
("setof", "Legacyobservations", ~9 per abstract, human side only - a label shortcut). A space is restored after
[a-z][.!?] before [A-Z][a-z] in all texts; in arXiv human-derived texts also after [,;:)] before a letter, and an
unseen lowercase run is split in two where both halves are frequent words (vocabulary from all other DetectRL
fields).
"""
import collections
import json
import os
import re

from corpus.loaders._util import doc, files

SOURCE = "DetectRL"

DOMAINS = {"arxiv": ("abstract", "abstract"), "xsum": ("document", "news"),
           "writing_prompt": ("story", "story"), "yelp_review": ("content", "review")}
HUMAN_KEY_DOMAIN = {v[0]: k for k, v in DOMAINS.items()}
# field -> (label, variant, generator (None = the record's LLM), attack, source field for the no-op check)
FIELDS = {
    "direct_prompt": (1, "plain", None, None, None),
    "prompt_few_shot": (1, "attack", None, "prompt_few_shot", "direct_prompt"),
    "prompt_SICO": (1, "attack", None, "prompt_SICO", "direct_prompt"),
    "paraphrase_polish_llm": (1, "paraphrased", None, "paraphrase_polish", "direct_prompt"),
    "paraphrase_back_translation_llm": (1, "paraphrased", None, "back_translation_google_en_zh_en", "direct_prompt"),
    "paraphrase_dipper_llm": (1, "paraphrased", None, "paraphrase_dipper", "direct_prompt"),
    "adversarial_character_llm": (1, "attack", None, "perturbation_character_deepwordbug", "direct_prompt"),
    "adversarial_word_llm": (1, "attack", None, "perturbation_word_textfooler", "direct_prompt"),
    "adversarial_character_word_llm": (1, "attack", None, "perturbation_char_word_textbugger", "direct_prompt"),
    "paraphrase_polish_human": (-1, "polished", None, "paraphrase_polish", "HUMAN"),
    "paraphrase_dipper_human": (-1, "paraphrased", "dipper", "paraphrase_dipper", "HUMAN"),
    "paraphrase_back_translation_human": (-1, "translated", "google-translate", "back_translation_google_en_zh_en",
                                          "HUMAN"),
    "adversarial_character_human": (0, "attack", "human", "perturbation_character_deepwordbug", "HUMAN"),
    "adversarial_word_human": (0, "attack", "human", "perturbation_word_textfooler", "HUMAN"),
    "adversarial_character_word_human": (0, "attack", "human", "perturbation_char_word_textbugger", "HUMAN"),
}
MIX_FILES = ["Data_Mixing/data_mixing_attacks_test.json", "Data_Mixing/llm_centered_mixing_test.json",
             "Data_Mixing/llm_centered_mixing_train.json", "Data_Mixing/multi_llm_mixing_test.json",
             "Data_Mixing/multi_llm_mixing_train.json", "Data_Mixing_Human/data_mixing_attacks_test.json",
             "Data_Mixing_Human/data_mixing_attacks_train.json", "Data_Mixing_Human/human_centered_mixing_test.json",
             "Data_Mixing_Human/human_centered_mixing_train.json",
             "Data_Mixing_Human/multi_human_mixing_test.json", "Data_Mixing_Human/multi_human_mixing_train.json"]
ATTACK_OF_TYPE = {f: v[3] for f, v in FIELDS.items()}
_SENT = re.compile(r"(?<=[.!?])\s+|(?<=[a-z][.!?])(?=[A-Z])")
_TOK = re.compile(r"[a-z]+")
_RUN = re.compile(r"[A-Za-z]{4,}")
_SENT_GLUE = re.compile(r"(?<=[a-z][.!?])(?=[A-Z][a-z])")
_PUNCT_GLUE = re.compile(r"(?<=[a-z][,;:)])(?=[A-Za-z]{2})")
# arXiv fields that carry the wrapped-line glue (human text or a transformation of it)
ARXIV_GLUED = {"HUMAN", "adversarial_character_human", "adversarial_word_human", "adversarial_character_word_human",
               "paraphrase_dipper_human", "paraphrase_back_translation_human"}


def _sentences(t):
    return [s for s in (" ".join(x.split()) for x in _SENT.split(t)) if len(s.split()) >= 4]


def _vocab(path):
    vocab = collections.Counter()
    for domain in sorted(DOMAINS):
        hkey = DOMAINS[domain][0]
        for e in _read(os.path.join(path, f"Benchmark/Original_Dataset/{domain}_2800.json")):
            for f in ["HUMAN", *FIELDS]:
                if domain == "arxiv" and f in ARXIV_GLUED:
                    continue
                v = e.get(hkey if f == "HUMAN" else f)
                if isinstance(v, str):
                    vocab.update(_TOK.findall(v.lower()))
    return vocab


def _split_word(w, vocab):
    lw = w.lower()
    if not (w.islower() or w[1:].islower()) or vocab[lw] > 0:
        return w
    best, at = 0, None
    for i in range(1, len(lw) - 1):
        a, b = lw[:i], lw[i:]
        if len(a) < 2 and a != "a":
            continue
        if min(vocab[a], vocab[b]) < 10:
            continue
        c = vocab[a] * vocab[b]  # most probable split ("emitters in", not "emitter sin")
        if c > best:
            best, at = c, i
    return w if at is None else w[:at] + " " + w[at:]


def _repair(t, vocab=None):
    """Restore spaces lost where DetectRL deleted newlines; returns (text, number of insertions)."""
    t2 = _SENT_GLUE.sub(" ", t)
    if vocab is not None:
        t2 = _PUNCT_GLUE.sub(" ", t2)
        t2 = _RUN.sub(lambda m: _split_word(m.group(0), vocab), t2)
    return t2, len(t2) - len(t)


def _read(fp):
    with open(fp, encoding="utf-8") as fh:
        return json.load(fh)


def load(path):
    bench = os.path.join(path, "Benchmark", "Benchmark_Data")
    test_sets = collections.defaultdict(set)
    for fp in files(bench, ["_test.json"]):
        if os.sep + "Varying_Length" + os.sep in fp:
            continue
        stem = os.path.relpath(fp, bench)[: -len(".json")]
        for x in _read(fp):
            if isinstance(x.get("text"), str):
                test_sets[x["text"].strip()].add(stem)

    vocab = _vocab(path)
    known = set()
    sent_group = {}
    for domain in sorted(DOMAINS):
        hkey, dom = DOMAINS[domain]
        rel = f"Benchmark/Original_Dataset/{domain}_2800.json"
        for e in _read(os.path.join(path, rel)):
            rid = e.get("id")
            group = f"{domain}:{rid}"
            llm = e.get("llm_type") or "unknown"
            human = (e.get(hkey) or "").strip()
            for s in _sentences(human) + _sentences(e.get("direct_prompt") or ""):
                h = hash(s)
                sent_group[h] = group if sent_group.get(h, group) == group else ""
            common = {"record_id": rid, "llm_type": llm}
            texts = {"HUMAN": human, **{f: (e.get(f) or "").strip() for f in FIELDS}}
            for v in texts.values():
                known.add(v)
            if human:
                t, n = _repair(e[hkey], vocab if domain == "arxiv" else None)
                yield doc(f"{rel}:{rid}:{hkey}", t, 0, "human", dom, subset=f"{domain}/human", group=group,
                          detectrl_test_sets=sorted(test_sets.get(human, ())), text_repairs=n, **common)
            for field, (label, variant, gen, attack, src) in FIELDS.items():
                t = texts[field]
                if not t or (src and t == texts[src]):
                    continue
                meta = dict(common, detectrl_test_sets=sorted(test_sets.get(t, ())))
                if attack:
                    meta["attack"] = attack
                t, meta["text_repairs"] = _repair(e[field], vocab if domain == "arxiv" and field in ARXIV_GLUED
                                                  else None)
                yield doc(f"{rel}:{rid}:{field}", t, label, gen or llm, dom, subset=f"{domain}/{field}",
                          group=group, variant=variant, **meta)

    mixed = {}
    for relb in MIX_FILES:
        fp = os.path.join(bench, relb)
        if not os.path.exists(fp):
            continue
        for i, x in enumerate(_read(fp)):
            t = x.get("text")
            if not isinstance(t, str) or not t.strip() or t.strip() in known:
                continue
            key = t.strip()
            if key in mixed:
                mixed[key]["files"].append(relb[: -len(".json")])
                continue
            mixed[key] = {"text": t, "first": f"{relb}:{i}", "row": x, "files": [relb[: -len(".json")]]}
    for key, m in mixed.items():
        x = m["row"]
        votes = collections.Counter(sent_group.get(hash(s)) for s in _sentences(key))
        votes.pop(None, None)
        votes.pop("", None)
        group = votes.most_common(1)[0][0] if votes else None
        domain = group.split(":")[0] if group else HUMAN_KEY_DOMAIN.get(x.get("data_type"))
        dom = DOMAINS[domain][1] if domain else "other"
        detectrl_label = x.get("label")
        kind = "human_centered" if detectrl_label == "human" else "llm_centered"
        meta = {"detectrl_label": detectrl_label, "mixing": kind, "data_type": x.get("data_type"),
                "detectrl_files": m["files"], "llm_type": x.get("llm_type")}
        if ATTACK_OF_TYPE.get(x.get("data_type")):
            meta["attack"] = ATTACK_OF_TYPE[x["data_type"]]
        t, meta["text_repairs"] = _repair(m["text"], vocab if domain == "arxiv" else None)
        yield doc(f"Benchmark/Benchmark_Data/{m['first']}", t, -1, x.get("llm_type") or "unknown", dom,
                  subset=f"data_mixing/{kind}", group=group, variant="mixed_spans", **meta)

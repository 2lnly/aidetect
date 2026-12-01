"""The corpus list (fixed order, decision 003 §1) and the role and caps of each public source (§2-3)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")

CORPORA = ["corpus_public", "corpus_frontier", "corpus_student", "corpus_essays",
           "corpus_claude", "corpus_redteam", "corpus_extra", "corpus_essays_claude", "corpus_extra_essays"]


def path(name):
    return os.path.join(PROCESSED, f"{name}.jsonl")


def before(name):
    """The corpora listed before `name` that exist (a builder filters only against these)."""
    out = []
    for c in CORPORA[:CORPORA.index(name)]:
        if os.path.exists(path(c)):
            out.append(path(c))
    return out


def existing():
    return [path(c) for c in CORPORA if os.path.exists(path(c))]


# role: "heldout" (all test), "train_test" (h(unit) % 8 == 0 -> test), "train"; caps per label (human, AI);
# mixed: cap of label -1 rows kept as split "mixed" (evaluation only); skip_subsets: subsets not used as rows.
# Order matters: deduplication keeps the first occurrence.
PUBLIC = [
    # held-out test sources (the first build's held-out families)
    ("liang_bias", "heldout", 300, 300, 100, ()),
    ("russell", "heldout", 150, 150, 0, ()),
    ("bench2026", "heldout", 500, 500, 0, ()),
    ("ai_polished", "heldout", 100, 0, 100, ()),
    ("essay_study", "heldout", 90, 180, 0, ()),
    # train + in-distribution test
    ("hart", "train_test", 500, 300, 0, ()),
    ("ghostbuster", "train_test", 500, 300, 0, ()),
    ("argugpt", "train_test", 500, 300, 0, ()),
    # train only (the first build's training pool)
    ("stylometric", "train", 200, 150, 0, ()),
    ("argpt", "train", 200, 150, 0, ()),
    ("jfleg", "train", 200, 150, 0, ()),
    ("biscope", "train", 200, 150, 0, ()),
    ("adadetectgpt", "train", 200, 150, 0, ()),
    ("binoculars", "train", 200, 150, 0, ()),
    ("cheat", "train", 200, 150, 0, ()),
    ("checkgpt", "train", 200, 150, 0, ()),
    ("dald", "train", 200, 150, 0, ()),
    ("dnagpt", "train", 200, 150, 0, ()),
    ("detectrl", "train", 200, 150, 0, ()),
    ("imbd", "train", 200, 150, 0, ()),
    ("detectaive", "train", 200, 150, 0, ()),
    ("lastde", "train", 200, 150, 0, ()),
    ("m4", "train", 200, 150, 0, ()),
    ("mixset", "train", 200, 150, 0, ()),
    ("raidar", "train", 200, 150, 0, ()),
    ("remodetect", "train", 200, 150, 0, ()),
    ("seqxgpt", "train", 200, 150, 0, ()),
    ("tocsin", "train", 200, 150, 0, ()),
    ("fluoroscopy", "train", 200, 150, 0, ()),
    ("hc3plus", "train", 200, 150, 0, ()),
    ("fastdetectgpt", "train", 200, 150, 0, ()),
    ("glimpse", "train", 200, 150, 0, ()),
]

FRONTIER = [
    ("slopbench", "heldout", 135, 296, 100, ()),
    ("editlens", "heldout", 75, 225, 100, ("nonnative_english", "human_detectors", "raid_10k")),
    ("mirage", "heldout", 120, 221, 0, ()),
    ("ytscript", "heldout", 20, 20, 0, ()),
    # DNA-DetectLLM's resamples of older benchmarks (M4, DetectRL, RealDet; unknown generators) are not frontier text
    ("dnadetectllm", "train", 160, 300, 0, ("DetectRL_multidomain_human_test", "DetectRL_multidomain_machine_test",
                                             "DetectRL_multillm_human_test", "DetectRL_multillm_machine_test",
                                             "M4_human_test", "M4_machine_test", "RealDet_human_test",
                                             "RealDet_machine_test")),
    ("eqbench", "train", 0, 180, 0, ()),
    # the first build's lechmazur file is the 2026-08-23 release; stories_wc/ (newer flagships) stays out of training
    ("lechmazur", "train", 0, 250, 0, ("stories_wc",)),
    ("slopforensics", "train", 0, 170, 0, ()),
    # HumanizerBench is split by tool (decision 003 §2): see scripts/build_corpus.py
    ("humanizerbench", "humanizer", 0, 0, 0, ()),
]

# evaluation-only loaders (whole documents, eval_docs) and the essay sources (build_essays.py)
EVAL_ONLY = ("kaggle_test", "asap", "wi_locness", "fce")  # never in PUBLIC/FRONTIER
ESSAY_LOADERS = ("daigt", "outfox", "ellipse", "gede")
ESSAY_SOURCES = ("ELLIPSE-Corpus", "LLM-AI-Generated-Text-Detection", "OUTFOX",
                 "Assessing-LLM-Text-Detection-in-Educational-Contexts")

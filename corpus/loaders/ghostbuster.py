"""Ghostbuster data (Verma et al. 2023, vivek3141/ghostbuster-data). The README is one line; the mapping below was
worked out from the files.

Main domains, one .txt per document (logprobs*/ subfolders hold token log-prob features and are skipped):
  essay/<v>/<i>.txt   IvyPanda essays, i = 1..1000          domain essay
  wp/<v>/<i>.txt      WritingPrompts stories, i = 1..1000   domain story
  reuter/<v>/<author>/<i>.txt  Reuter 50-50 news, 50 authors x 20   domain news
  <v>: human -> label 0; gpt -> ChatGPT (gpt-3.5-turbo per the paper); gpt_prompt1, gpt_prompt2, gpt_writing,
  gpt_semantic -> ChatGPT generations for the same item with the paper's alternative prompts (independent
  generations, not rewrites of gpt/<i>; kept as variant "plain" with meta prompt_variant); claude -> Claude.
  essay/prompts/<i>.txt and wp/prompts/<i>.txt are the generation prompts of item i (kept in meta of the ChatGPT
  docs); reuter/gpt/<author>/headlines/<i>.txt the headline each reuter/gpt*/<author>/<i> was written from.
Groups: essay/wp human, gpt and gpt_* files with the same i answer the same prompt (verified by prompt overlap)
-> group "<domain>:<i>". The claude files are not aligned with the prompts or the human files (different
prompts, not in the release) -> group None. Reuters headlines are not aligned with the human file of the same
index (they match articles of the same author) -> group "reuter:<author>" for every Reuters file.
other/: bawe (BAWE university student writing), ets (ETS non-native TOEFL essays), lang8 and pelic (learner
texts), toefl91 (Liang et al.'s TOEFL-91, human) -> label 0; gptzero/{gpt,human} (50 + 50 texts, generator not
stated) -> label 1 "gpt" / 0; undetectable/ (100 ChatGPT texts of essay/wp/reuter gpt humanized with
undetectable.ai) -> label 1 "humanized", grouped with the matched source document (word overlap).
perturb/<type>/<n>/<k>.txt and perturb_old/<type>/<n>/<k>.txt: 200 human/ChatGPT documents (labels.txt) with n
perturbations of each type; level 0 is an exact copy of a main document (skipped) and identifies the source, whose
group the perturbed copies join. Perturbed texts identical to the source or to a lower level of the same type
are skipped. char_*, word_adj, word_syn, sent_adj, para_adj and all perturb_old types are rule-based edits
(variant "attack", label of the source); sent_paraph / para_paraph replace n sentences / paragraphs by a
model paraphrase (paraphraser not named): ChatGPT sources stay label 1 ("paraphrased"), human sources become
label -1 ("paraphrased", generator "unknown").
"""
import hashlib
import os
import re

from corpus.loaders._util import doc, open_text

SOURCE = "ghostbuster-data"
CORPUS_SOURCE = "ghostbuster"

DOMAIN = {"essay": "essay", "wp": "story", "reuter": "news"}
VARIANTS = ["human", "gpt", "gpt_prompt1", "gpt_prompt2", "gpt_semantic", "gpt_writing", "claude"]
OTHER_HUMAN = {"bawe": "student_writing", "ets": "student_writing", "lang8": "student_writing",
               "pelic": "student_writing", "toefl91": "student_writing"}
PERTURB_PARAPHRASE = {"sent_paraph", "para_paraph"}


def _rd(p):
    with open_text(p) as fh:
        return fh.read()


def _norm(t):
    return re.sub(r"\s+", " ", t).strip()


def _words(t):
    return set(re.findall(r"[a-z]{4,}", t.lower()))


def _num_txt(d):
    return sorted((f for f in os.listdir(d) if f.endswith(".txt")), key=lambda f: int(f[:-4]))


def _gen(v):
    return {"human": "human", "claude": "claude"}.get(v, "gpt-3.5-turbo")


def _main(path):
    """(doc_id, text, label, generator, domain, subset, group, meta) of the essay / wp / reuter documents."""
    for dom in ("essay", "wp"):
        prompts = {}
        for f in _num_txt(os.path.join(path, dom, "prompts")):
            prompts[int(f[:-4])] = _rd(os.path.join(path, dom, "prompts", f)).strip()
        for v in VARIANTS:
            d = os.path.join(path, dom, v)
            for f in _num_txt(d):
                i = int(f[:-4])
                meta = {"item": i, "folder": v}
                if v.startswith("gpt"):
                    meta["prompt_variant"] = v
                    meta["prompt"] = prompts.get(i)
                group = None if v == "claude" else f"{dom}:{i}"
                yield (f"{dom}/{v}/{i}", _rd(os.path.join(d, f)), 0 if v == "human" else 1, _gen(v), DOMAIN[dom],
                       f"{dom}/{v}", group, meta)
    authors = sorted(a for a in os.listdir(os.path.join(path, "reuter", "human"))
                     if os.path.isdir(os.path.join(path, "reuter", "human", a)))
    for v in VARIANTS:
        for a in authors:
            d = os.path.join(path, "reuter", v, a)
            for f in _num_txt(d):
                i = int(f[:-4])
                meta = {"item": i, "author": a, "folder": v}
                if v.startswith("gpt"):
                    meta["prompt_variant"] = v
                    h = os.path.join(path, "reuter", "gpt", a, "headlines", f)
                    if os.path.exists(h):
                        meta["headline"] = _rd(h).strip()
                yield (f"reuter/{v}/{a}/{i}", _rd(os.path.join(d, f)), 0 if v == "human" else 1, _gen(v), "news",
                       f"reuter/{v}", f"reuter:{a}", meta)


def load(path):
    main = list(_main(path))
    by_text = {}
    for m in main:
        by_text.setdefault(_norm(m[1]), m)
    for doc_id, text, label, gen, dom, subset, group, meta in main:
        if not text.strip():  # 6 empty essay/human files
            continue
        yield doc(doc_id, text, label, gen, dom, subset=subset, group=group, lang="en", **meta)

    # other/
    other = os.path.join(path, "other")
    for name, dom in OTHER_HUMAN.items():
        d = os.path.join(other, name)
        for f in _num_txt(d):
            yield doc(f"other/{name}/{f[:-4]}", _rd(os.path.join(d, f)), 0, "human", dom, subset=f"other/{name}",
                      lang="en", item=int(f[:-4]))
    for sub, label in (("gpt", 1), ("human", 0)):
        d = os.path.join(other, "gptzero", sub)
        for f in _num_txt(d):
            yield doc(f"other/gptzero/{sub}/{f[:-4]}", _rd(os.path.join(d, f)), label, "gpt" if label else "human",
                      "other", subset=f"other/gptzero/{sub}", lang="en", item=int(f[:-4]))
    pool = [(m, _words(m[1])) for m in main if m[5] in ("essay/gpt", "wp/gpt", "reuter/gpt")]
    d = os.path.join(other, "undetectable")
    for f in _num_txt(d):
        text = _rd(os.path.join(d, f))
        w = _words(text)
        scored = sorted(((len(w & s) / (len(w | s) + 1), m[0]) for m, s in pool), reverse=True)
        meta = {"item": int(f[:-4]), "humanizer": "undetectable.ai"}
        src = next(m for m, _ in pool if m[0] == scored[0][1])
        if scored[0][0] >= 0.25 and scored[0][0] >= 1.5 * scored[1][0]:
            meta.update(source_doc=src[0], source_match=round(scored[0][0], 3))
            dom, group = src[4], src[6]
        else:
            dom, group = "other", None
        yield doc(f"other/undetectable/{f[:-4]}", text, 1, "gpt-3.5-turbo", dom, subset="other/undetectable",
                  group=group, variant="humanized", lang="en", **meta)

    # perturb/, perturb_old/
    for root in ("perturb", "perturb_old"):
        labels = [int(x) for x in _rd(os.path.join(path, root, "labels.txt")).split()]
        types = sorted(t for t in os.listdir(os.path.join(path, root)) if os.path.isdir(os.path.join(path, root, t)))
        src_of = {}
        for k in range(len(labels)):
            t0 = _norm(_rd(os.path.join(path, root, types[0], "0", f"{k}.txt")))
            m, how = by_text.get(t0), "exact"
            if m is None:  # level-0 copy differs slightly from the released file: best word-overlap match
                w = _words(t0)
                m = max((mm for mm in main if mm[5].split("/")[1] in ("human", "gpt")),
                        key=lambda mm: len(w & _words(mm[1])) / (len(w | _words(mm[1])) + 1))
                how = "word_overlap"
            assert m[2] == labels[k], (root, k, m[0], labels[k])
            src_of[k] = (m, how)
        for t in types:
            levels = sorted((int(x) for x in os.listdir(os.path.join(path, root, t)) if x.isdigit()))
            for k in range(len(labels)):
                m, how = src_of[k]
                base = _norm(_rd(os.path.join(path, root, t, "0", f"{k}.txt")))
                seen = {hashlib.sha1(base.encode()).hexdigest()}
                for n in levels:
                    if n == 0:
                        continue
                    text = _rd(os.path.join(path, root, t, str(n), f"{k}.txt"))
                    h = hashlib.sha1(_norm(text).encode()).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    label, gen = m[2], m[3]
                    if t in PERTURB_PARAPHRASE:
                        variant = "paraphrased"
                        if label == 0:
                            label, gen = -1, "unknown"
                    else:
                        variant = "attack"
                    yield doc(f"{root}/{t}/{n}/{k}", text, label, gen, m[4], subset=f"{root}/{t}", group=m[6],
                              variant=variant, lang="en", perturbation=t, n_perturbations=n, perturb_index=k,
                              source_doc=m[0], source_label=m[2], source_match=how)

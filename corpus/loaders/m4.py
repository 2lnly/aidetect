"""M4 (Wang et al., EACL 2024: multi-generator, multi-domain, multilingual MGT benchmark; github.com/mbzuai-nlp/M4).

data/<domain>_<model>.jsonl: one row per human source with the human text and one machine text generated from a
prompt built from it (title, question, headline...). Schemas differ per file:
  most files          human_text, machine_text, prompt, model, source, source_ID/source_id
  *_bloomz            human text in "abstract" (arxiv) or "text" (reddit/wikihow/wikipedia); machine text in
                      "machine_abstract" / "machine_answer" ("machine_text" there is prompt + output)
  peerread_*          lists: human_text = the paper's human reviews, machine_text = 4 reviews from 4 prompts;
                      peerread_bloomz has human_reviews / bloom_reviews (its chatgpt_/davinci_reviews duplicate
                      peerread_chatgpt / peerread_davinci exactly and are not re-yielded) plus title and abstract
  urdu_chatGPT        prompt key spelt "promt"
Every human text (label 0) and machine text (label 1, variant plain) is yielded; human texts recur in every file of
a domain (the builder deduplicates them). Non-English files are yielded with lang set (ar, bg, de, id, zh, ru, ur).
group = "<file>:<index>" of the first row (in sorted file order) with the same human text (peerread: same paper),
so a human text and all its generations across generators share one group.

Cleaning: empty machine texts are skipped (reddit_cohere has 1780). Some outputs start by echoing their prompt
(arxiv_flant5 repeats the title, reddit_flant5 the question, wikihow_dolly2 the whole prompt, peerread_llama and a
few peerread_dolly the prompt with the paper title/abstract filled in): the echoed prefix is cut and
meta["prompt_echo_stripped"] = True; nothing is kept if fewer than 5 words remain.
peerread_llama rows say model "flan-t5" while the file name says llama; its outputs echo the prompt as decoder-only
LMs do, so generator "llama" (record value in meta["record_model"]).
wikihow_dolly2's "title" column is constant (the real title is inside the prompt); its outputs often restate the
human-written headline.
"""
import hashlib
import os

from ._util import doc, read_jsonl

SOURCE = "M4"

DOMAIN = {"arxiv": "abstract", "wikipedia": "wiki", "wikihow": "web", "reddit": "qa", "peerread": "review",
          "arabic": "wiki", "bulgarian": "news", "germanwikipedia": "wiki", "id-newspaper": "news", "qazh": "qa",
          "russian": "other", "urdu": "news"}
LANG = {"arabic": "ar", "bulgarian": "bg", "germanwikipedia": "de", "id-newspaper": "id", "qazh": "zh",
        "russian": "ru", "urdu": "ur"}


def _key(text):
    return hashlib.sha1(" ".join(text.split()).encode()).hexdigest()


def _pos_after(text, nonspace):
    """Index in text just after its first `nonspace` non-whitespace characters."""
    n = 0
    for i, ch in enumerate(text):
        if not ch.isspace():
            n += 1
            if n == nonspace:
                return i + 1
    return len(text)


def _strip_echo(m, prompt, title=None, abstract=None):
    """Cut a leading echo of the prompt (repeatedly for peer-review prompts). Returns (text, stripped?)."""
    stripped = False
    sq = "".join(m.split())
    if prompt and "{" not in prompt and "+ title" not in prompt:
        p = "".join(prompt.split())
        if p and sq.startswith(p):
            m, stripped = m[_pos_after(m, len(p)):].lstrip(" \t\n.,:;"), True
    for _ in range(5):
        if title is None or not m.strip().lower().startswith(("please write", "write a peer review")):
            break
        sq = "".join(m.split())
        for frag in ("".join((abstract or "").split())[-80:], "".join(title.split())):
            if frag and frag in sq:
                m, stripped = m[_pos_after(m, sq.index(frag) + len(frag)):].lstrip(" \t\n.,:;"), True
                break
        else:
            break
    return m.strip(), stripped


def _row_texts(fname, r):
    """(human texts, machine texts, prompts) of a row as lists."""
    if fname.startswith("peerread_bloomz"):
        return r["human_reviews"], r["bloom_reviews"], r["prompts"]
    if fname.startswith("peerread"):
        return r["human_text"], r["machine_text"], r["prompt"]
    human = r.get("human_text")
    if human is None:
        human = r.get("abstract") if "abstract" in r else r.get("text")
    if "machine_abstract" in r:
        machine = r["machine_abstract"]
    elif "machine_answer" in r:
        machine = r["machine_answer"]
    else:
        machine = r.get("machine_text")
    return [human], [machine], [r.get("prompt", r.get("promt"))]


def load(path):
    ddir = os.path.join(path, "data")
    files = sorted(f for f in os.listdir(ddir) if f.endswith(".jsonl"))
    papers = {}
    for r in read_jsonl(os.path.join(ddir, "peerread_bloomz.jsonl")):
        papers[(r["source"], str(r["id"]))] = (r["title"], r["abstract"])
    groups = {}
    for fname in files:
        stem = fname[:-6]
        dom_key, file_model = stem.rsplit("_", 1)
        dom_key = dom_key.split("_")[0]
        domain, lang = DOMAIN[dom_key], LANG.get(dom_key, "en")
        peer = dom_key == "peerread"
        for i, r in enumerate(read_jsonl(os.path.join(ddir, fname))):
            humans, machines, prompts = _row_texts(fname, r)
            if not isinstance(prompts, list):
                prompts = [prompts] * len(machines)
            sid = r.get("source_ID", r.get("source_id", r.get("id", r.get("a_id", r.get("answer_id")))))
            if peer:
                gkey = ("peerread", r["source"], str(sid))
                title, abstract = papers.get((r["source"], str(sid)), (None, None))
            else:
                h0 = humans[0] if isinstance(humans[0], str) else ""
                gkey = (dom_key, _key(h0)) if h0.strip() else (fname, i)
                title = abstract = None
            group = groups.setdefault(gkey, f"{fname}:{i}")
            meta = {"source_id": None if sid is None else str(sid), "orig_source": r.get("source")}
            for j, h in enumerate(humans):
                if isinstance(h, str) and h.strip():
                    yield doc(f"{fname}:{i}:human:{j}", h, 0, "human", domain, subset=stem, group=group, lang=lang,
                              **meta)
            model = r.get("model") or file_model
            extra = {}
            if fname == "peerread_llama.jsonl":
                model, extra["record_model"] = "llama", r.get("model")
            for j, (m, p) in enumerate(zip(machines, prompts)):
                if not isinstance(m, str) or not m.strip():
                    continue
                m2, stripped = _strip_echo(m, p if isinstance(p, str) else None, title, abstract)
                if stripped:
                    if len(m2.split()) < 5 and lang != "zh":
                        continue
                    extra2 = dict(extra, prompt_echo_stripped=True)
                else:
                    extra2 = extra
                yield doc(f"{fname}:{i}:machine:{j}", m2, 1, model, domain, subset=stem, group=group, lang=lang,
                          file_model=file_model, **meta, **extra2)

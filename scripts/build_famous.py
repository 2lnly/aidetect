"""The six famous public-domain passages (evaluation only, REBUILD.md §6.4): an opening and a middle passage each of
Pride and Prejudice, A Tale of Two Cities and Federalist No. 10.

The first build's edition is not recorded (Project Gutenberg answered 503 then and now). Sources here:
- Standard Ebooks editions on GitHub (git clones in data/raw/famous/, commits recorded in _provenance.tsv);
- Federalist No. 10 from the Avalon Project (Yale Law School), saved as data/raw/famous/avalon_fed10.html.
Passages are whole paragraphs from the start of the chosen chapter, trimmed at the sentence end closest to the first
build's word count (archive/results/own_texts.csv): the middle passage starts at the book's middle chapter
(Federalist: its middle paragraph).

Writes data/processed/eval_famous.jsonl (ignored) and data/processed/eval_famous_ids.json (frozen).

  .venv/bin/python -I scripts/build_famous.py
"""
import datetime
import html
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "famous")
PROV = os.path.join(ROOT, "data", "raw", "_provenance.tsv")
OUT = os.path.join(ROOT, "data", "processed", "eval_famous.jsonl")
IDS = os.path.join(ROOT, "data", "processed", "eval_famous_ids.json")
TARGET = {"federalist10_middle": 481, "federalist10_opening": 383, "pride_prejudice_middle": 396,
          "pride_prejudice_opening": 385, "tale_two_cities_middle": 379, "tale_two_cities_opening": 587}
REPOS = {"pride": "jane-austen_pride-and-prejudice", "tale": "charles-dickens_a-tale-of-two-cities"}
AVALON = "https://avalon.law.yale.edu/18th_century/fed10.asp"


def clean(s):
    s = re.sub(r"<[^>]+>", "", s)
    return " ".join(html.unescape(s).split())


def xhtml_paragraphs(path):
    s = open(path, encoding="utf-8").read()
    return [clean(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", s, flags=re.S) if clean(p)]


def chapters(repo):
    d = os.path.join(RAW, repo, "src", "epub", "text")
    fs = [f for f in os.listdir(d) if f.startswith("chapter-")]
    key = lambda f: [int(x) for x in re.findall(r"\d+", f)]  # noqa: E731
    return [os.path.join(d, f) for f in sorted(fs, key=key)]


def take(paras, target):
    """Whole paragraphs from the start, then trimmed at the sentence end closest to `target` words."""
    out, n = [], 0
    for p in paras:
        out.append(p)
        n += len(p.split())
        if n >= target:
            break
    text = "\n\n".join(out)
    ends = [m.end() for m in re.finditer(r"[.!?][\"'”’)]*(?=\s|$)", text)]
    best = min(ends, key=lambda e: abs(len(text[:e].split()) - target)) if ends else len(text)
    return text[:best]


def main():
    have = {l.split("\t")[0] for l in open(PROV, encoding="utf-8")}
    prov = []
    today = datetime.date.today().isoformat()
    for repo in REPOS.values():
        rel = f"data/raw/famous/{repo}"
        if rel not in have:
            c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.join(RAW, repo), capture_output=True,
                               text=True).stdout.strip()
            prov.append(f"{rel}\thttps://github.com/standardebooks/{repo}\t{c}\tpublic domain (Standard Ebooks CC0 "
                        f"dedication for their edition)\t{today}\tfamous-text eval passages\n")
    if "data/raw/famous/avalon_fed10.html" not in have:
        prov.append(f"data/raw/famous/avalon_fed10.html\t{AVALON}\tdownloaded {today}\tpublic domain text (1787)\t"
                    f"{today}\tFederalist No. 10, famous-text eval passages\n")
    if prov:
        with open(PROV, "a", encoding="utf-8") as fh:
            fh.writelines(prov)
    docs = {}
    for key, repo in REPOS.items():
        ch = chapters(repo)
        name = "pride_prejudice" if key == "pride" else "tale_two_cities"
        docs[f"{name}_opening"] = (take(xhtml_paragraphs(ch[0]), TARGET[f"{name}_opening"]), os.path.basename(ch[0]))
        mid = ch[len(ch) // 2]
        docs[f"{name}_middle"] = (take(xhtml_paragraphs(mid), TARGET[f"{name}_middle"]), os.path.basename(mid))
    s = open(os.path.join(RAW, "avalon_fed10.html"), encoding="utf-8", errors="replace").read()
    paras = [clean(p) for p in re.split(r"(?i)<p[^>]*>", s)]
    i0 = next(i for i, p in enumerate(paras) if p.startswith("To the People of the State of New York"))
    i1 = next(i for i, p in enumerate(paras) if i > i0 and p.startswith("PUBLIUS"))
    body = [p for p in paras[i0 + 1:i1] if p]
    docs["federalist10_opening"] = (take(body, TARGET["federalist10_opening"]), "fed10 opening")
    docs["federalist10_middle"] = (take(body[len(body) // 2:], TARGET["federalist10_middle"]), "fed10 middle")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w", encoding="utf-8") as fh:
        for k in sorted(docs):
            text, where = docs[k]
            fh.write(json.dumps({"id": f"famous:{k}", "text": text, "label": 0, "source": "famous",
                                 "meta": {"from": where, "n_words": len(text.split()),
                                          "n_words_first_build": TARGET[k]}}, ensure_ascii=False) + "\n")
            print(k, where, len(text.split()), "words (first build", TARGET[k], ")")
    os.replace(OUT + ".tmp", OUT)
    if not os.path.exists(IDS):
        json.dump([f"famous:{k}" for k in sorted(docs)], open(IDS, "w"), indent=0)


if __name__ == "__main__":
    main()

"""The `textbook` evaluation set: OpenStax textbook sections from before 2022-11 (edited human prose, evaluation only).

The module ids are the first build's 79 (`archive/results/docs_textbook.csv`: 8 per book, 7 from Introduction to
Philosophy), so the selection is the same; the commit is each book repository's last commit before 2022-11-01
(the first build's commit is not recorded). Clones go to data/raw/openstax/osbooks-<book> (blob-less, nothing is
executed); CNXML is read as data. Text = the module's paragraphs (<para>) in document order, outside note and example
boxes; equations, figures, tables, exercises, glossaries, media, lists and titles are left out. This rule reproduces
the first build's word counts best (median ratio 1.00, 50 of 79 within 5%; with titles, list items and boxes the
median was 1.25), so it is probably close to the lost build_textbook_eval.py.

Writes data/processed/eval_textbook.jsonl (ignored) and data/processed/eval_textbook_ids.json (frozen, committed).

  .venv/bin/python -I scripts/build_textbook_eval.py
"""
import csv
import datetime
import json
import os
import subprocess
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "openstax")
PROV = os.path.join(ROOT, "data", "raw", "_provenance.tsv")
OUT = os.path.join(ROOT, "data", "processed", "eval_textbook.jsonl")
IDS = os.path.join(ROOT, "data", "processed", "eval_textbook_ids.json")
CUTOFF = "2022-11-01"
SKIP = {"equation", "math", "figure", "table", "exercise", "glossary", "media", "image", "metadata", "problem",
        "solution", "commentary", "footnote", "code", "preformat", "newline", "space"}
BLOCK = {"para", "item", "title"}  # never inlined by text_of


def git(args, cwd=None):
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    r = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def local(tag):
    return tag.rsplit("}", 1)[-1]


def text_of(el):
    """Inline text of an element, skipping math and other non-prose children."""
    parts = [el.text or ""]
    for ch in el:
        if local(ch.tag) not in SKIP and local(ch.tag) not in BLOCK | {"list", "section", "note", "example"}:
            parts.append(text_of(ch))
        parts.append(ch.tail or "")
    return " ".join("".join(parts).split())


def paragraphs(el, out):
    for ch in el:
        t = local(ch.tag)
        if t in SKIP or t in ("note", "example"):
            continue
        if t == "para":
            s = text_of(ch)
            if s:
                out.append(s)
        else:
            paragraphs(ch, out)
    return out


def module_text(path):
    root = ET.parse(path).getroot()
    title = next((text_of(e) for e in root.iter() if local(e.tag) == "title"), "")
    content = next((e for e in root if local(e.tag) == "content"), None)
    return title, "\n\n".join(paragraphs(content, []) if content is not None else [])


def main():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "archive", "results", "docs_textbook.csv"), encoding="utf-8")))
    books = sorted({r["book"] for r in rows})
    os.makedirs(RAW, exist_ok=True)
    have = {l.split("\t")[0] for l in open(PROV, encoding="utf-8")}
    prov = []
    commits = {}
    for b in books:
        d = os.path.join(RAW, f"osbooks-{b}")
        url = f"https://github.com/openstax/osbooks-{b}"
        if not os.path.exists(os.path.join(d, ".git")):
            git(["clone", "-q", "--filter=blob:none", "--no-checkout", url, d])
        c = git(["rev-list", "-1", f"--before={CUTOFF}", "origin/HEAD"], cwd=d) or git(
            ["rev-list", "-1", f"--before={CUTOFF}", "HEAD"], cwd=d)
        git(["checkout", "-q", c], cwd=d)
        date = git(["show", "-s", "--format=%cs", c], cwd=d)
        commits[b] = (c, date)
        rel = f"data/raw/openstax/osbooks-{b}"
        if rel not in have:
            prov.append(f"{rel}\t{url}\t{c}\tCC BY-NC-SA 4.0 (LICENSE of the repo at HEAD; check at this commit)\t"
                        f"{datetime.date.today().isoformat()}\ttextbook eval set; last commit before {CUTOFF} "
                        f"(committed {date}); the first build's commit is not recorded\n")
        print(b, c[:12], date, flush=True)
    if prov:
        with open(PROV, "a", encoding="utf-8") as fh:
            fh.writelines(prov)
    out, missing = [], []
    for r in rows:
        _, b, m = r["doc_id"].split(":")
        p = os.path.join(RAW, f"osbooks-{b}", "modules", m, "index.cnxml")
        if not os.path.exists(p):
            missing.append(r["doc_id"])
            continue
        title, text = module_text(p)
        out.append({"id": r["doc_id"], "text": text, "label": 0, "source": "openstax", "subset": b, "title": title,
                    "meta": {"commit": commits[b][0], "commit_date": commits[b][1], "title_first_build": r["title"],
                             "n_words_first_build": int(r["n_words"]), "n_words": len(text.split())}})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w", encoding="utf-8") as fh:
        for x in out:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(OUT + ".tmp", OUT)
    if not os.path.exists(IDS):
        json.dump([x["id"] for x in out], open(IDS, "w"), indent=0)
    ratio = [x["meta"]["n_words"] / max(x["meta"]["n_words_first_build"], 1) for x in out]
    same_title = sum(x["title"] == x["meta"]["title_first_build"] for x in out)
    print(f"{len(out)} sections, {len(missing)} missing {missing}; titles equal to the first build's: "
          f"{same_title}/{len(out)}; words / first build's: min {min(ratio):.2f} median "
          f"{sorted(ratio)[len(ratio) // 2]:.2f} max {max(ratio):.2f}")


if __name__ == "__main__":
    main()

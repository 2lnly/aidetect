"""LLM Creative Story-Writing Benchmark (github.com/lechmazur/writing): `stories_wc/<model>/story_wc_<n>.txt`.

26 writer models x up to 400 stories (600-800 words) written to the same 400 constrained briefs `prompts_wc/
prompt_wc_<n>.txt`; group = "prompt_wc_<n>". 19 model folders keep the raw response format: a first line repeating
the file name, the story inside <story></story> tags and a running word count "[123]" after every sentence (as the
prompt demands). The 7 newest folders were already cleaned by the author (tags and counts removed, leaving double
spaces). To give every model the same surface form the loader drops the file-name line, keeps the content of the last
<story> block (one ernie-5.1 file holds 5 successive drafts; 4 gemma files lack the closing tag), deletes "[n]" counts
and collapses runs of spaces; meta["cleaned"] says what was done. Everything under data/ and reports/ is judge
verdicts, statistics or analysis prose. No licence statement in the repository.

Subset "release-2026-08-23": the GitHub release asset stories-part-0001.jsonl.zst (12,255 stories by 47 models,
downloaded to data/raw/frontier/lechmazur_release/, sha256 checked against the release's SHA256SUMS). This is the
first build's local copy (FACTS §6.6: "12,255 stories, 47 models"), so training uses it; stories_wc/ (newer models)
stays out of training (decision 003, REBUILD.md §10 item 9). Same raw format, same cleaning.
"""
import os
import re

from corpus.loaders._util import doc, read_jsonl

SOURCE = "frontier/lechmazur_writing"
CORPUS_SOURCE = "frontier"
FAMILY = "frontier:lechmazur"

_FILE = re.compile(r"story_wc_(\d+)\.txt")
_BLOCK = re.compile(r"<story>(.*?)(?:</story>|\Z)", re.S)
_COUNT = re.compile(r"[ \t]*\[\d+\]")
_COUNT_GLUED = re.compile(r"[ \t]*\[\d+\](?=[A-Za-z0-9(\u201c\u2018]|[\"']\w)")  # next sentence starts right after
_SPACES = re.compile(r"[ \t]{2,}")


def _clean(raw, fname):
    steps = []
    t = raw
    first, _, rest = t.partition("\n")
    if first.strip() == fname:
        t = rest
        steps.append("filename_line")
    blocks = _BLOCK.findall(t)
    if blocks:
        t = blocks[-1]
        steps.append("story_tags" if len(blocks) == 1 else f"last_of_{len(blocks)}_story_blocks")
    t2 = _COUNT_GLUED.sub(" ", t)  # "hungry. [13]Cogs" -> "hungry. Cogs"
    t2 = _COUNT.sub("", t2)
    if t2 != t:
        steps.append("word_counts")
    t = _SPACES.sub(" ", t2)
    t = "\n".join(line.strip() for line in t.strip().splitlines())
    return t, steps


def load(path):
    root = os.path.join(path, "stories_wc")
    for model in sorted(os.listdir(root)):
        d = os.path.join(root, model)
        if not os.path.isdir(d):
            continue
        names = [(int(m.group(1)), f) for f in os.listdir(d) if (m := _FILE.fullmatch(f))]
        for n, f in sorted(names):
            raw = open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
            text, steps = _clean(raw, f)
            yield doc(f"{model}/{n}", text, 1, model, "story", subset="stories_wc", group=f"prompt_wc_{n}",
                      model_raw=model, prompt_id=f"prompt_wc_{n}", story_file=f, cleaned=steps)

    rel = os.path.join(os.path.dirname(path), "lechmazur_release", "stories-part-0001.jsonl.zst")
    if os.path.exists(rel):
        for r in read_jsonl(rel):
            n = int(r["story_idx"])
            text, steps = _clean(r["text"], f"story_wc_{n}.txt")
            yield doc(f"release/{r['story_id']}", text, 1, r["model_id"], "story", subset="release-2026-08-23",
                      group=f"prompt_wc_{n}", model_raw=r["model_id"], prompt_id=f"prompt_wc_{n}",
                      sha256_raw=r.get("sha256"), cleaned=steps)

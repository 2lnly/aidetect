"""EQ-Bench Creative Writing Benchmark v3 (github.com/EQ-bench/creative-writing-bench): model outputs.

Texts come from `creative_bench_runs.zip` -> `creative_bench_runs.json` (read in memory, never extracted): one run per
tested model, `creative_tasks[iteration][prompt_id]["results_by_modifier"][seed]["model_response"]` (32 prompts x 3
iterations, each with its own seed modifier). Responses with generation_failed / empty text are skipped; judge
scores and judge prose are not kept. `results/*.html` are the "sample outputs" pages of 31 older models; they repeat
the run texts verbatim except for `ministral-3b.html` (model absent from the runs file), so HTML outputs are yielded
only when their text is not already in the runs file. `elo_results.zip` (pairwise judge verdicts),
`data/human_writing_profile.json` (n-gram statistics, no texts) and the prompt/criteria files are not documents.
group = "prompt<id>" (all models' outputs for one writing prompt). No licence statement in the repository.
"""
import html
import json
import os
import re

from corpus.loaders._util import doc, files, zip_members

SOURCE = "frontier/EQ-bench_creative-writing-bench"
CORPUS_SOURCE = "frontier"
FAMILY = "frontier:EQ-bench"

# The two chatgpt-4o-latest runs are different snapshots; the repository's HTML pages name them by date.
SNAPSHOT = {"run1__openai_chatgpt-4o-latest": "chatgpt-4o-latest-2025-01-29",
            "run1__chatgpt-4o-latest": "chatgpt-4o-latest-2025-03-27"}
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_WORD = re.compile(r"\w")
_BLOCK = re.compile(r'<div class="prompt-container">(.*?)(?=<div class="prompt-container">|\Z)', re.S)
_ID = re.compile(r'<div id="prompt-(\d+)-(\d+)" class="collapsible-content')
_OUT = re.compile(r'<div class="response-content">\s*<strong>Model Output:</strong><br>(.*?)</div>\s*'
                  r'<div class="judge-content">', re.S)


def _generator(raw):
    """Model name as given, minus the OpenRouter provider prefix ("anthropic/") and ":free" routing suffix."""
    return raw.split("/", 1)[-1].removesuffix(":free")


def _lang(text):
    return "zh" if len(_CJK.findall(text)) > 0.3 * max(1, len(_WORD.findall(text))) else "en"


def _key(text):
    return " ".join(text.split())


def _int_order(d):
    return sorted(d, key=lambda k: (int(k) if str(k).isdigit() else 10 ** 9, str(k)))


def load(path):
    prompts = json.load(open(os.path.join(path, "data", "creative_writing_prompts_v3.json"), encoding="utf-8"))
    (name, raw), = zip_members(os.path.join(path, "creative_bench_runs.zip"))
    runs = json.loads(raw)
    seen = set()
    for rk in sorted(runs):
        run = runs[rk]
        model_raw = run.get("test_model") or rk
        gen = SNAPSHOT.get(rk, _generator(model_raw))
        tasks = run.get("creative_tasks") or {}
        for it in _int_order(tasks):
            for pid in _int_order(tasks[it]):
                t = tasks[it][pid]
                for seed, rr in (t.get("results_by_modifier") or {}).items():
                    text = rr.get("model_response") or ""
                    if rr.get("generation_failed") or not text.strip():
                        continue
                    seen.add(_key(text))
                    p = prompts.get(str(pid), {})
                    meta = dict(model_raw=model_raw, run_key=rk, prompt_id=str(pid), iteration=int(it),
                                seed_modifier=seed, prompt_title=p.get("title"), prompt_category=p.get("category"),
                                run_start=run.get("start_time"))
                    if "</think>" in text:
                        meta["contains_think_tag"] = True
                    yield doc(f"{rk}/{it}/{pid}", text, 1, gen, "story", subset="creative_bench_runs",
                              group=f"prompt{pid}", lang=_lang(text), **meta)
    for f in files(os.path.join(path, "results"), [".html"]):
        stem = os.path.basename(f)[:-5]
        page = open(f, encoding="utf-8", errors="replace").read()
        for block in _BLOCK.findall(page):
            mi, mo = _ID.search(block), _OUT.search(block)
            if not (mi and mo):
                continue
            text = html.unescape(mo.group(1)).strip()
            if not text or _key(text) in seen:
                continue
            seen.add(_key(text))
            it, pid = mi.groups()
            p = prompts.get(pid, {})
            yield doc(f"html/{stem}/{it}/{pid}", text, 1, stem.split("__", 1)[-1], "story", subset="results_html",
                      group=f"prompt{pid}", lang=_lang(text), model_raw=stem, prompt_id=pid, iteration=int(it),
                      prompt_title=p.get("title"), prompt_category=p.get("category"))

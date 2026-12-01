"""DALD (Zeng et al., NeurIPS 2024): https://github.com/cong-bzeng/DALD.

exp_{model}/data/{dataset}_{model}.raw_data.json in the Fast-DetectGPT format {"original", "sampled"} (150 pairs per
file) with .args.json; models claude-3-opus-20240229, gpt-3.5-turbo-0301, gpt-4-0613; datasets xsum (news), writing
(WritingPrompts), pubmed (PubMedQA "Question: ... Answer: ..."), german (WMT16 German news, lang "de") and apps
(programming problems, gpt-4-0613 only).

Text datasets: "sampled" = chat-model continuation of the first 30 tokens of the human text (pubmed: of the
question), trimmed to the original's length -> label 1, variant "plain", meta continuation_of_prefix. Human
"original" -> label 0. group = f"{dataset}:{index}" (same seed, so the same originals recur across models).
apps: original = "Question: ... Input and Output: ... Solution:<<<SEP>>>" + a JSON list of human solutions, and
sampled = the same (human) problem statement + GPT-4's answer. Only the answers are documents: the first human
solution (JSON-decoded; label 0) and GPT-4's answer with the problem statement stripped (label 1); both are code
(domain "other"). Problem statements are prompts and are skipped.
"""
import json
import os

from corpus.loaders._util import doc, files

SOURCE = "DALD"

DOMAIN = {"xsum": "news", "writing": "story", "pubmed": "medical", "german": "news", "english": "news",
          "apps": "other", "squad": "wiki"}
SEP = "<<<SEP>>>"


def _first_solution(rest):
    rest = rest.strip()
    for tail in ("", '"]', '\\"]', '"]]'):
        try:
            v = json.loads(rest + tail)
        except ValueError:
            continue
        if isinstance(v, list) and v and isinstance(v[0], str):
            return v[0], bool(tail)
    try:
        v, _ = json.JSONDecoder().raw_decode(rest[1:] if rest.startswith("[") else rest)
        if isinstance(v, str):
            return v, False
    except ValueError:
        pass
    return None, True


def _skip_prefix(s, target):
    """Index in s just after its non-whitespace characters spell `target`, or None if they do not."""
    k = 0
    for pos, c in enumerate(s):
        if k == len(target):
            return pos
        if c.isspace():
            continue
        if c != target[k]:
            return None
        k += 1
    return len(s) if k == len(target) else None


def _apps(rel, d):
    for i, (o, s) in enumerate(zip(d["original"], d["sampled"])):
        if SEP not in o:
            continue
        question, rest = o.split(SEP, 1)
        group = f"apps:{i}"
        sol, truncated = _first_solution(rest)
        if sol and sol.strip():
            yield doc(f"{rel}:original:{i}", sol, 0, "human", "other", subset="apps", group=group, index=i,
                      content="code", truncated=truncated)
        # the sampler dropped the last word ("Solution:") and the GPT-2 decode removed some spaces (" ," -> ","),
        # so strip the problem statement by matching its non-whitespace characters
        end = _skip_prefix(s, "".join(question.split()[:-1]))
        if end is None:
            continue
        ans = s[end:].strip()
        if ans:
            yield (i, group, ans)


def load(path):
    for fp in files(path, [".raw_data.json"]):
        rel = os.path.relpath(fp, path)
        name = os.path.basename(fp)[: -len(".raw_data.json")]
        dataset, model = name.split("_", 1)
        with open(fp, encoding="utf-8") as fh:
            d = json.load(fh)
        domain = DOMAIN.get(dataset, "other")
        lang = "de" if dataset == "german" else "en"
        if dataset == "apps":
            for x in _apps(rel, d):
                if isinstance(x, tuple):
                    i, group, ans = x
                    yield doc(f"{rel}:sampled:{i}", ans, 1, model, "other", subset="apps", group=group, index=i,
                              content="code", problem_statement_removed=True)
                else:
                    yield x
            continue
        for i, t in enumerate(d["original"]):
            if t and t.strip():
                yield doc(f"{rel}:original:{i}", t, 0, "human", domain, subset=dataset, group=f"{dataset}:{i}",
                          lang=lang, index=i)
        for i, t in enumerate(d["sampled"]):
            if t and t.strip():
                yield doc(f"{rel}:sampled:{i}", t, 1, model, domain, subset=dataset, group=f"{dataset}:{i}",
                          lang=lang, index=i, continuation_of_prefix=True)

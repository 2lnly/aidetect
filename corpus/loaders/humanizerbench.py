"""HumanizerBench monthly cycles (HumanizerBench/humanizerbench at ffafef4; cycle data under data/ CC BY 4.0, code MIT).

Each `data/cycles/<Month YYYY>/` (June-November 2026) has `samples.json` (30-33 AI-written source texts per cycle, by
one model from each of OpenAI, Google and Anthropic, written for 10-11 resolved prompts in `prompts.json`) and
`tests.json` (each humanizer tool's output for each sample, with meaning_preservation / readability) and
`detector-scores.json` (per output: GPTZero, Originality, Copyleaks, Winston, ZeroGPT, and Pangram from October;
raw_score is the benchmark's bypass score, 1 = judged human, stored as meta["detectors"]["<slug>_bypass"]).
There are no human texts. Samples -> label 1 plain; tool outputs -> label 1 variant "humanized" with meta["tool"]
(humanizer slug) and meta["cycle"]. generator is the source model's version from `leaderboard.json`
(`source_model_versions`, by vendor), the sample's slug is kept in meta. group = sample id.
Skipped: tests with no output (status flagged / tool_unavailable), outputs identical to their input
(flagged / identical_to_input), and, where a tool returned the same text for two samples of a cycle (a stale output;
6 cases, all in June/August), the copy with the lower meaning_preservation (the one attached to the wrong sample).
"""
import datetime
import os

from corpus.loaders._util import doc, read_json

SOURCE = "frontier/HumanizerBench_humanizerbench"
CORPUS_SOURCE = "frontier"
FAMILY = "frontier:HumanizerBench"

DOMAIN = {"academic_essay": "essay", "application_essay": "essay", "blog_post": "web", "marketing_copy": "web",
          "news_article": "news", "discussion_board": "social", "business_email": "email"}
VENDOR = (("claude", "anthropic"), ("gpt", "openai"), ("gemini", "google"))


def _cycles(root):
    names = [n for n in os.listdir(root) if os.path.isfile(os.path.join(root, n, "samples.json"))]
    return sorted(names, key=lambda n: datetime.datetime.strptime(n, "%B %Y"))


def load(path):
    root = os.path.join(path, "data", "cycles")
    for cycle in _cycles(root):
        cdir = os.path.join(root, cycle)
        iso = datetime.datetime.strptime(cycle, "%B %Y").strftime("%Y-%m")
        samples = read_json(os.path.join(cdir, "samples.json"))
        tests = read_json(os.path.join(cdir, "tests.json"))
        scores = read_json(os.path.join(cdir, "detector-scores.json"))
        prompts = {p["slug"]: p for p in read_json(os.path.join(cdir, "prompts.json"))}
        versions = read_json(os.path.join(cdir, "leaderboard.json")).get("source_model_versions") or {}
        det, det_ver = {}, {}
        for s in scores:
            det.setdefault(s["test_id"], {})[s["detector_slug"] + "_bypass"] = s["raw_score"]
            if s.get("model_version"):
                det_ver.setdefault(s["test_id"], {})[s["detector_slug"]] = s["model_version"]
        info = {}
        for s in samples:
            slug = s["source_model_slug"]
            vendor = next((v for p, v in VENDOR if slug.startswith(p)), None)
            gen = versions.get(vendor) or slug
            p = prompts.get(s["prompt_slug"], {})
            meta = dict(cycle=cycle, sample_id=s["id"], category=s["category"], prompt_slug=s["prompt_slug"],
                        prompt=p.get("resolved"), source_model_slug=slug, generated_at=s.get("generated_at"),
                        word_count=s.get("word_count"))
            info[s["id"]] = (gen, s["category"], meta)
            yield doc(f"sample:{s['id']}", s["input_text"], 1, gen, DOMAIN[s["category"]], subset=f"{iso}/samples",
                      group=s["id"], **meta)
        best = {}  # a tool sometimes returned the same text for two samples (stale output): keep the best-matching one
        for t in tests:
            out = t.get("output_text") or ""
            if out and (out not in best or (t.get("meaning_preservation") or 0) > (best[out].get("meaning_preservation") or 0)):
                best[out] = t
        for t in tests:
            out = t.get("output_text") or ""
            if not out.strip() or out == t["input_text"] or best[out] is not t:
                continue
            gen, category, smeta = info[t["sample_id"]]
            meta = {k: smeta[k] for k in ("cycle", "sample_id", "category", "prompt_slug", "source_model_slug")}
            meta.update(tool=t["humanizer_slug"], test_id=t["id"], status=t["status"],
                        failure_reason_code=t.get("failure_reason_code"), retry_count=t.get("retry_count"),
                        completed_at=t.get("completed_at"), meaning_preservation=t.get("meaning_preservation"),
                        readability=t.get("readability"), detectors=det.get(t["id"], {}))
            if t["id"] in det_ver:
                meta["detector_versions"] = det_ver[t["id"]]
            yield doc(f"test:{t['id']}", out, 1, gen, DOMAIN[category], subset=f"{iso}/tests", group=t["sample_id"],
                      variant="humanized", **meta)

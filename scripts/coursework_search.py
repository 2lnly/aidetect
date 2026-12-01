"""GitHub repository search for the anonymised student-writing and IB sets (REBUILD.md 6.5).

Repository search is used only to get repository names. Each query is paginated (100 per page, at most 1000 hits
per query); a query with 1001-4000 hits is split by repository creation date until each part fits, and a broader one
keeps only GitHub's 1000 best matches. Results go
to git-ignored files:

  data/raw/<set>/_search/hits.jsonl    one line per (query, repository) hit, with the repository metadata
  data/raw/<set>/_search/queries.tsv   query id, query, search date, total hit count, hits fetched, parts

The token comes from `gh auth token` and is never printed. Search API limit: 30 requests a minute.

  .venv/bin/python -I scripts/coursework_search.py student_academic [--queries FILE]
  .venv/bin/python -I scripts/coursework_search.py ib
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = "pushed:<2022-11-30"

STUDENT_QUERIES = [
    f'"lab report" language:TeX {PRE}',
    f'"lab report" {PRE}',
    f'"lab reports" {PRE}',
    f'"laboratory report" {PRE}',
    f'"physics lab" language:TeX {PRE}',
    f'"chemistry lab" {PRE}',
    f'"biology lab" {PRE}',
    f'"engineering lab" report {PRE}',
    f'"lab" "report" language:TeX {PRE}',
    f'NEA {PRE}',
    f'"non-exam assessment" {PRE}',
    f'"non exam assessment" {PRE}',
    f'"A level" "computer science" project {PRE}',
    f'"A-level" coursework {PRE}',
    f'"A level" coursework {PRE}',
    f'"GCSE" coursework {PRE}',
    f'"EPQ" {PRE}',
    f'"extended project" {PRE}',
    f'coursework language:TeX {PRE}',
    f'coursework report {PRE}',
    f'"coursework" essay {PRE}',
    f'"undergraduate thesis" {PRE}',
    f'"bachelor thesis" language:TeX {PRE}',
    f'"bachelor\'s thesis" {PRE}',
    f'"bachelor project" report {PRE}',
    f'"senior thesis" {PRE}',
    f'"honours thesis" {PRE}',
    f'"honors thesis" {PRE}',
    f'"undergraduate dissertation" {PRE}',
    f'dissertation undergraduate {PRE}',
    f'"final year project" report {PRE}',
    f'"final year project" dissertation {PRE}',
    f'"third year project" {PRE}',
    f'"capstone" report language:TeX {PRE}',
    f'"project report" language:TeX {PRE}',
    f'"final report" language:TeX {PRE}',
    f'"course project" report {PRE}',
    f'"semester project" report {PRE}',
    f'"term paper" {PRE}',
    f'"research paper" "english class" {PRE}',
    f'"seminar paper" {PRE}',
    f'"essay" "english class" {PRE}',
    f'"english essays" {PRE}',
    f'"college essays" {PRE}',
    f'"my essays" {PRE}',
    f'"essays" writing class {PRE}',
    f'"writing portfolio" {PRE}',
    f'"english composition" {PRE}',
    f'"english 101" {PRE}',
    f'"freshman composition" {PRE}',
    f'"rhetoric" essay class {PRE}',
    f'"ESL" essays {PRE}',
    f'"ESL" writing {PRE}',
    f'"IELTS" essays {PRE}',
    f'"TOEFL" essays {PRE}',
    f'"academic writing" essays {PRE}',
    f'"reflection paper" {PRE}',
    f'"reflective essay" {PRE}',
    f'"literature review" assignment {PRE}',
    f'"assignment" report language:TeX {PRE}',
    f'"homework" essay {PRE}',
    f'"school report" {PRE}',
    f'"school project" report {PRE}',
    f'"science fair" report {PRE}',
    f'"history essay" {PRE}',
    f'"philosophy essay" {PRE}',
    f'"philosophy paper" {PRE}',
    f'"economics essay" {PRE}',
    f'"psychology paper" {PRE}',
    f'"sociology essay" {PRE}',
    f'"essay" university course {PRE}',
    f'"report" "ENGR" language:TeX {PRE}',
    f'"PHYS" lab language:TeX {PRE}',
    f'"CHEM" lab report {PRE}',
    f'"ECE" lab report {PRE}',
    f'"EE" lab report {PRE}',
    f'"ME" lab report {PRE}',
    f'"CS" "final report" {PRE}',
    f'"technical report" course {PRE}',
    f'"design report" language:TeX {PRE}',
    f'"experiment report" {PRE}',
    # second round (more essays and school work)
    f'essays {PRE}',
    f'essay language:TeX {PRE}',
    f'essay in:name {PRE}',
    f'"english class" {PRE}',
    f'"english essay" {PRE}',
    f'"argumentative essay" {PRE}',
    f'"persuasive essay" {PRE}',
    f'"research essay" {PRE}',
    f'"final paper" {PRE}',
    f'"term papers" {PRE}',
    f'"position paper" class {PRE}',
    f'"history paper" {PRE}',
    f'"writing assignments" {PRE}',
    f'"writing assignment" {PRE}',
    f'"ENGL" essay {PRE}',
    f'"WRIT" essay {PRE}',
    f'"english as a second language" {PRE}',
    f'"english learner" writing {PRE}',
    f'"lab writeup" {PRE}',
    f'"lab write-up" {PRE}',
    f'writeup course language:TeX {PRE}',
    f'"homework" report language:TeX {PRE}',
    f'"high school" essay {PRE}',
    f'"high school" project report {PRE}',
    f'"A2" coursework {PRE}',
    f'"computing project" {PRE}',
    f'"AQA" project {PRE}',
    f'"OCR" "computer science" coursework {PRE}',
    f'"year 12" project {PRE}',
    f'"year 13" project {PRE}',
    f'"MSc dissertation" {PRE}',
    f'"master thesis" language:TeX {PRE}',
    f'"masters thesis" {PRE}',
    f'"individual project" report {PRE}',
    f'"group project" report language:TeX {PRE}',
    f'"mini project" report {PRE}',
    f'"report" university course language:TeX {PRE}',
]

IB_QUERIES = [
    '"extended essay"',
    '"extended essay" language:TeX',
    'IB language:TeX IA',
    'IB "internal assessment"',
    '"internal assessment" language:TeX',
    '"math IA"',
    '"maths IA"',
    '"mathematics IA"',
    '"physics IA"',
    '"chemistry IA"',
    '"biology IA"',
    '"economics IA"',
    '"geography IA"',
    '"ESS IA"',
    '"history IA"',
    '"psychology IA"',
    '"computer science IA"',
    '"business IA"',
    '"IB IA"',
    '"IB math"',
    '"IB maths"',
    '"IB physics"',
    '"IB chemistry"',
    '"IB biology"',
    '"IB economics"',
    '"IB extended essay"',
    '"IB EE"',
    '"TOK essay"',
    '"theory of knowledge"',
    'TOK IB',
    '"International Baccalaureate"',
    'IBDP',
    '"IB diploma"',
    '"mathematical exploration"',
    '"math exploration" IB',
    '"maths exploration"',
    '"exploration" IB math',
    'IB HL IA',
    'IB SL IA',
    'IB EE language:TeX',
    'IB essay',
    'IB coursework',
    '"world studies" essay',
    '"extended essay" ' + PRE,
    '"internal assessment" ' + PRE,
    'IB IA ' + PRE,
    'IB EE ' + PRE,
    'IB math ' + PRE,
    'IB physics ' + PRE,
]


def token():
    return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()


class Searcher:
    def __init__(self):
        self.tok = token()
        self.last = 0.0

    def get(self, q, page):
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {"q": q, "per_page": 100, "page": page})
        for attempt in range(8):
            wait = 2.2 - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + self.tok,
                                                       "Accept": "application/vnd.github+json",
                                                       "X-GitHub-Api-Version": "2022-11-28"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.load(r)
                    rem = int(r.headers.get("X-RateLimit-Remaining", "1"))
                    if rem == 0:
                        reset = int(r.headers.get("X-RateLimit-Reset", str(int(time.time()) + 60)))
                        time.sleep(max(1, reset - time.time() + 1))
                    return data
            except urllib.error.HTTPError as e:
                if e.code in (403, 429):
                    reset = e.headers.get("X-RateLimit-Reset")
                    ra = e.headers.get("Retry-After")
                    s = int(ra) if ra else (max(5, int(reset) - time.time() + 1) if reset else 30)
                    print(f"  rate limited, sleeping {s:.0f}s", file=sys.stderr)
                    time.sleep(s)
                    continue
                if e.code == 422:
                    return {"total_count": 0, "items": [], "error": "422"}
                print(f"  HTTP {e.code}, retry", file=sys.stderr)
                time.sleep(10 * (attempt + 1))
            except Exception as e:  # network hiccup
                print(f"  {type(e).__name__}: {e}, retry", file=sys.stderr)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError("search failed: " + q)

    def total(self, q):
        d = self.get(q, 1)
        return d.get("total_count", 0), d

    def all_pages(self, q, first):
        items = list(first.get("items", []))
        total = min(first.get("total_count", 0), 1000)
        page = 2
        while len(items) < total and page <= 10:
            d = self.get(q, page)
            got = d.get("items", [])
            if not got:
                break
            items += got
            page += 1
        return items


def date_parts(lo, hi):
    """Split [lo, hi] (dates) in two halves."""
    a = datetime.date.fromisoformat(lo)
    b = datetime.date.fromisoformat(hi)
    mid = a + (b - a) / 2
    return [(lo, mid.isoformat()), ((mid + datetime.timedelta(days=1)).isoformat(), hi)]


def run_query(s, q):
    """Return (total_count, items, parts) for q, splitting by creation date when over 1000 hits."""
    total, first = s.total(q)
    if total <= 1000 or total > SPLIT_MAX:
        # very broad queries: keep GitHub's 1000 best matches instead of splitting into dozens of parts
        return total, s.all_pages(q, first), 1
    items, parts = [], 0
    stack = [("2008-01-01", datetime.date.today().isoformat())]
    while stack:
        lo, hi = stack.pop(0)
        sub = f"{q} created:{lo}..{hi}"
        t, f = s.total(sub)
        if t > 1000 and lo != hi:
            stack[:0] = date_parts(lo, hi)
            continue
        items += s.all_pages(sub, f)
        parts += 1
    return total, items, parts


SPLIT_MAX = 4000
KEEP = ("full_name", "html_url", "created_at", "pushed_at", "updated_at", "size", "fork", "language", "description",
        "stargazers_count", "default_branch", "archived", "topics")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["student_academic", "ib"])
    ap.add_argument("--queries", help="file with one query per line (default: the built-in list)")
    a = ap.parse_args()
    qs = STUDENT_QUERIES if a.set == "student_academic" else IB_QUERIES
    if a.queries:
        qs = [l.strip() for l in open(a.queries) if l.strip() and not l.startswith("#")]
    out = os.path.join(ROOT, "data", "raw", a.set, "_search")
    os.makedirs(out, exist_ok=True)
    qpath = os.path.join(out, "queries.tsv")
    done = set()
    if os.path.exists(qpath):
        for line in open(qpath):
            p = line.rstrip("\n").split("\t")
            if len(p) > 1 and p[0] != "qid":
                done.add(p[1])
    else:
        with open(qpath, "w") as f:
            f.write("qid\tquery\tsearch_date\ttotal_count\tfetched\tparts\n")
    nq = sum(1 for _ in open(qpath)) - 1
    s = Searcher()
    for q in qs:
        if q in done:
            continue
        nq += 1
        qid = f"q{nq:03d}"
        total, items, parts = run_query(s, q)
        today = datetime.date.today().isoformat()
        with open(os.path.join(out, "hits.jsonl"), "a") as f:
            for it in items:
                rec = {k: it.get(k) for k in KEEP}
                rec["license"] = (it.get("license") or {}).get("spdx_id")
                rec["qid"] = qid
                f.write(json.dumps(rec) + "\n")
        with open(qpath, "a") as f:
            f.write(f"{qid}\t{q}\t{today}\t{total}\t{len(items)}\t{parts}\n")
        print(f"{qid} total={total} fetched={len(items)} parts={parts} :: {q}", flush=True)


if __name__ == "__main__":
    main()

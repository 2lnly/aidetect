"""Clone the candidate repositories of a coursework search (REBUILD.md 6.5) under anonymised directory names.

Reads data/raw/<set>/_search/hits.jsonl (coursework_search.py), keeps repositories that pass a metadata pre-filter
(not a fork, not archived-empty, not obviously a template/tool/notes repository by name or description, under a size
cap), and clones each with `git clone --filter=blob:none --no-checkout` (history and trees, no blobs, no working
tree) into data/raw/<set>/repo_NNNN/. Blobs are fetched lazily later, only for the files that are read.
Nothing from the clones is executed: no checkout, no hooks, no submodules, no LFS smudge.

Private map (git-ignored): data/raw/<set>/_repos.tsv  (repo id, full name, URL, created, pushed, licence, ...)
Status:                     data/raw/<set>/_clone_status.tsv

  .venv/bin/python -I scripts/coursework_clone.py ib [--jobs 8] [--limit N]
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="/bin/false",
           GCM_INTERACTIVE="never")
GITCFG = ["-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never", "-c", "core.fsmonitor=false",
          "-c", "submodule.recurse=false"]

# names/descriptions of repositories that are not coursework (templates, tools, notes, solutions collections)
BAD = re.compile(r"\b(template|templates|boilerplate|starter|skeleton|latex[- ]?class|documentclass|\.cls\b|"
                 r"generator|plugin|extension|library|framework|theme|awesome|cheat ?sheets?|"
                 r"lecture[- ]?notes|course[- ]?notes|class[- ]?notes|slides|syllabus|bot\b|api\b|sdk\b|"
                 r"dataset|corpus|scraper|crawler|grader|autograder|website|blog|portfolio site|resume|cv\b|"
                 r"dotfiles|config|homepage|jekyll|hugo|wordpress)", re.I)
REPO_FIELDS = ["repo_id", "full_name", "html_url", "created_at", "pushed_at", "license", "fork", "size", "language",
               "stars", "qids"]


def load_hits(path):
    repos = {}
    for line in open(path):
        h = json.loads(line)
        k = h["full_name"].lower()
        if k in repos:
            repos[k]["qids"].add(h["qid"])
        else:
            h["qids"] = {h["qid"]}
            repos[k] = h
    return repos


def prefilter(h, max_kb):
    if h.get("fork"):
        return "fork"
    if not h.get("size"):
        return "empty"
    if h["size"] > max_kb:
        return "too large"
    text = " ".join([h["full_name"].split("/", 1)[1].replace("-", " ").replace("_", " "), h.get("description") or "",
                     " ".join(h.get("topics") or [])])
    if BAD.search(text):
        return "template/tool/notes by name or description"
    return None


def clone(url, dest):
    t0 = time.time()
    tmp = dest + ".tmp"
    if os.path.exists(tmp):
        subprocess.run(["rm", "-rf", tmp])
    try:
        r = subprocess.run(["git", *GITCFG, "clone", "--quiet", "--filter=blob:none", "--no-checkout",
                            "--no-recurse-submodules", url, tmp], env=ENV, capture_output=True, text=True,
                           timeout=600, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        subprocess.run(["rm", "-rf", tmp])
        return "timeout", time.time() - t0
    if r.returncode != 0:
        subprocess.run(["rm", "-rf", tmp])
        return "fail: " + r.stderr.strip().splitlines()[-1][:120] if r.stderr.strip() else "fail", time.time() - t0
    os.rename(tmp, dest)
    return "ok", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["student_academic", "ib"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-kb", type=int, default=400_000)
    ap.add_argument("--only", help="file with full names to clone (one per line); default: all that pass the filter")
    a = ap.parse_args()
    base = os.path.join(ROOT, "data", "raw", a.set)
    repos = load_hits(os.path.join(base, "_search", "hits.jsonl"))
    only = None
    if a.only:
        only = {l.strip().lower() for l in open(a.only) if l.strip()}
    mpath = os.path.join(base, "_repos.tsv")
    known = {}
    if os.path.exists(mpath):
        for r in csv.DictReader(open(mpath), delimiter="\t"):
            known[r["full_name"].lower()] = r
    nxt = max([int(r["repo_id"].split("_")[1]) for r in known.values()] + [0]) + 1
    pre = {}
    todo = []
    for k, h in sorted(repos.items(), key=lambda kv: (kv[1]["created_at"], kv[0])):
        why = prefilter(h, a.max_kb)
        if only is not None and k not in only:
            why = why or "not selected"
        pre[why] = pre.get(why, 0) + 1
        if why:
            continue
        if k not in known:
            rid = f"repo_{nxt:04d}"
            nxt += 1
            known[k] = {"repo_id": rid, "full_name": h["full_name"], "html_url": h["html_url"],
                        "created_at": h["created_at"], "pushed_at": h["pushed_at"], "license": h.get("license") or "none",
                        "fork": h["fork"], "size": h["size"], "language": h.get("language") or "",
                        "stars": h.get("stargazers_count", 0), "qids": ",".join(sorted(h["qids"]))}
        if not os.path.isdir(os.path.join(base, known[k]["repo_id"])):
            todo.append(known[k])
    with open(mpath + ".new", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REPO_FIELDS, delimiter="\t")
        w.writeheader()
        for r in sorted(known.values(), key=lambda r: r["repo_id"]):
            w.writerow(r)
    os.replace(mpath + ".new", mpath)
    print("prefilter:", {str(k): v for k, v in pre.items()}, flush=True)
    if a.limit:
        todo = todo[:a.limit]
    print(f"cloning {len(todo)} repositories with {a.jobs} jobs", flush=True)
    spath = os.path.join(base, "_clone_status.tsv")
    with cf.ThreadPoolExecutor(a.jobs) as ex, open(spath, "a") as st:
        futs = {ex.submit(clone, r["html_url"] + ".git", os.path.join(base, r["repo_id"])): r for r in todo}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            r = futs[fu]
            status, secs = fu.result()
            st.write(f"{r['repo_id']}\t{status}\t{secs:.1f}\n")
            st.flush()
            if i % 50 == 0 or not status.startswith("ok"):
                print(f"{i}/{len(todo)} {r['repo_id']} {status[:60]} {secs:.1f}s", flush=True)


if __name__ == "__main__":
    main()

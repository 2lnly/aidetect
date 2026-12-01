"""Review cards and final documents for the anonymised student-writing and IB sets (REBUILD.md 6.5).

  cards:  read data/raw/<set>/_cand/*.json (coursework_extract.py), apply the automatic filters (>= 300 prose words,
          English, no template text, the git-date rule, near-duplicates by 8-word shingles), rank the rest and
          write review cards (excerpts) to data/raw/<set>/_review/cards_NN.txt plus data/raw/<set>/_review/auto.tsv.
  build:  read the review decisions (data/raw/<set>/_review/decisions_*.tsv: cid, decision, doc_type, subject,
          reason, names), keep at most 2 documents per repository and per owner, anonymise the text (title block,
          names, ids, emails, schools) and write data/raw/<set>/docs/<prefix>_NNNN.json, the private source rows in
          data/raw/_private_sources.tsv and data/raw/<set>/_build_stats.json.

  report: write data/raw/<set>/SEARCH.md (queries, hit counts, clone/filter/review/build counts).

All outputs are under data/raw/ (git-ignored). Nothing from the repositories is executed. The review decisions
(data/raw/<set>/_review/decisions_*.tsv, written by reviewer-model subagents reading the cards, plus a hand-written
decisions_zz_overrides.tsv for IB) cannot be regenerated identically: back them up with _private_sources.tsv.

Commands of the 2026-12-01 build:
  cards ib --per-repo 3 --batch 50 --min-rel 1                                   (cards 01-14)
  cards student_academic --per-repo 1 --batch 50 --min-rel 3 \
        --quota lab=300,thesis=200,report=200,school=150,essay=50,other=0         (round 1, cards 01-18)
  cards student_academic --per-repo 1 --batch 48 --min-rel 3 --exclude-reviewed \
        --quota essay=200,school=40,lab=0,thesis=0,report=0,other=0               (round 2, cards 19-23)
  build ib --post-max 50 --min-prose 500
  build student_academic --cluster-cap 15 --max-docs 480
  report ib; report student_academic
(each as `.venv/bin/python -I scripts/coursework_build.py ...`)
"""
import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import re
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUT = "2022-11-30"
FMT_PREF = {"tex": 0, "docx": 1, "md": 2, "txt": 3, "pdf": 4}
WORD = re.compile(r"[A-Za-z\u00C0-\u024F]+(?:['\u2019][A-Za-z]+)?")

IB_TERMS = [r"\binternational baccalaureate\b", r"\bextended essay\b", r"\binternal assessment\b", r"\bib\b",
            r"\btheory of knowledge\b", r"\btok\b", r"\bknowledge quest", r"\bresearch question\b",
            r"\bword count\b", r"\bcandidate\b", r"\bpersonal engagement\b", r"\bexploration\b", r"\bcriterion\b",
            r"\bhl\b", r"\bsl\b", r"\bareas? of knowledge\b", r"\bways of knowing\b", r"\bdiploma\b",
            r"\bcommentary\b", r"\bib (math|physics|chemistry|biology|economics|history)"]
SA_TERMS = [r"\blab(oratory)? report\b", r"\bexperiment\b", r"\bhypothesis\b", r"\bmethod(ology)?\b",
            r"\bconclusion\b", r"\bresults?\b", r"\bdiscussion\b", r"\bin this (report|essay|paper|project)\b",
            r"\bthis (report|essay|thesis|dissertation)\b", r"\bcourse\b", r"\bassignment\b", r"\bstudent\b",
            r"\bthesis\b", r"\bdissertation\b", r"\bnea\b", r"\bcoursework\b", r"\bstakeholder", r"\bend user",
            r"\bprofessor\b", r"\bteacher\b", r"\bclass\b"]


def shingles(text):
    w = [x.lower() for x in re.findall(r"\w+", text)]
    return {zlib.crc32(" ".join(w[i:i + 8]).encode()) for i in range(max(0, len(w) - 7))}


def load(sset):
    base = os.path.join(ROOT, "data", "raw", sset)
    repos = {r["repo_id"]: r for r in csv.DictReader(open(os.path.join(base, "_repos.tsv")), delimiter="\t")}
    cands, meta = [], {}
    for f in sorted(glob.glob(os.path.join(base, "_cand", "repo_*.json"))):
        r = json.load(open(f))
        meta[r["repo_id"]] = {"authors": r.get("authors", []), "error": r.get("error")}
        for i, c in enumerate(r["cands"]):
            c["cid"] = f"{r['repo_id']}:{i}"
            c["repo_id"] = r["repo_id"]
            cands.append(c)
    return base, repos, cands, meta


IB_STRONG = [r"International Baccalaureate", r"[Ee]xtended [Ee]ssay", r"[Ii]nternal [Aa]ssessment",
             r"[Tt]heory of [Kk]nowledge", r"\bIB\b", r"\bTOK\b", r"[Rr]esearch [Qq]uestion",
             r"[Kk]nowledge [Qq]uestion", r"[Ww]ord [Cc]ount", r"[Pp]ersonal [Ee]ngagement", r"\bIBDP\b",
             r"[Mm]athematical [Ee]xploration", r"\b[HS]L\b", r"[Cc]riterion [A-E]\b"]
IB_PATH = re.compile(r"(^|[^a-z])(ia|ee|tok|extended.?essay|exploration|ib|criterion|crit|investigation|"
                     r"ibdp|hl|sl)([^a-z]|$)")


def relevance(c, sset):
    text = "\n".join(c["paras"])
    p = c["path"].lower()
    if sset == "ib":
        return sum(1 for t in IB_STRONG if re.search(t, text)) + 2 * bool(IB_PATH.search(p))
    low = (c["path"] + "\n" + text).lower()
    hits = sum(1 for t in SA_TERMS if re.search(t, low))
    if re.search(r"(report|essay|thesis|dissertation|lab|nea|coursework|paper|assignment|project|writeup|write-up)",
                 p):
        hits += 3
    return hits


def is_pre(c, repo):
    return (c["mode"] == "pre" and c["author_date"][:10] < CUT and c["committer_date"][:10] < CUT
            and repo["created_at"][:10] < CUT)


def auto_filter(sset, repos, cands):
    """Return {cid: reason or None} and the ordered list of surviving candidates."""
    why = {}
    for c in cands:
        repo = repos[c["repo_id"]]
        fl = c["flags"]
        if sset == "student_academic" and not (is_pre(c, repo) and repo["pushed_at"][:10] < CUT):
            why[c["cid"]] = "not dated before 2022-11-30"
        elif c["prose_words"] < 300:
            why[c["cid"]] = "under 300 prose words"
        elif c["stop_ratio"] < 0.25:
            why[c["cid"]] = "not English prose"
        elif fl["template"] >= 0.6:
            why[c["cid"]] = "template text"
        elif (re.search(r"(^|/)(gpl|license|licence|copying)[^/]*$", c["path"], re.I) or c["prose_words"] > 80000
              or any("Project Gutenberg" in p for p in c["paras"][:40] + c["paras"][-40:])):
            why[c["cid"]] = "licence text or book"
        elif fl["software"] >= 8:
            why[c["cid"]] = "software documentation"
        elif re.search(r"(^|/)readme\.(md|txt|rst|markdown)$", c["path"], re.I) and fl["software"] >= 3:
            why[c["cid"]] = "software documentation"
        else:
            why[c["cid"]] = None
    alive = [c for c in cands if why[c["cid"]] is None]
    # near-duplicates: preferred version first (pre before post, then format, then file-name score, then length)
    for c in alive:
        c["_rel"] = relevance(c, sset)
    alive.sort(key=lambda c: (c["mode"] != "pre", FMT_PREF.get(c["fmt"], 9), -c["_rel"], -c["prose_words"]))
    seen = {}
    out = []
    for c in alive:
        sh = shingles("\n".join(c["paras"]))
        if not sh:
            why[c["cid"]] = "under 300 prose words"
            continue
        hits = collections.Counter(seen[s] for s in sh if s in seen)
        if hits:
            other, n = hits.most_common(1)[0]
            if n >= 0.5 * len(sh):
                why[c["cid"]] = "duplicate of " + other
                continue
        for s in sh:
            seen.setdefault(s, c["cid"])
        out.append(c)
    return why, out


def card(c, repo):
    paras = c["paras"]
    n = len(paras)
    lines = [f"### {c['cid']}",
             f"file: {c['path']} | format: {c['fmt']} | version: {c['mode']} | git date: {c['author_date'][:10]} | "
             f"prose words: {c['prose_words']} | paragraphs: {n}"]
    show = list(range(min(n, 16)))
    if n > 16:
        show += [None] + list(range(max(16, n - 4), n))
    for i in show:
        if i is None:
            lines.append(f"  ... ({n - 20} paragraphs not shown)")
            continue
        w = paras[i].split()
        lines.append(f"  P{i}: " + " ".join(w[:16]) + (f" ...[{len(w)} words]" if len(w) > 16 else ""))
    prose = [p for p in paras if len(p.split()) >= 30]
    if prose:
        first = prose[0].split()
        lines.append("FIRST PROSE: " + " ".join(first[:90]))
        allw = " ".join(prose).split()
        mid = len(allw) // 2
        lines.append("MIDDLE: " + " ".join(allw[mid:mid + 110]))
    return "\n".join(lines) + "\n\n"


GROUPS = [("school", r"NEA|non.exam|A.level|GCSE|EPQ|extended project|school|science fair"),
          ("essay", r"essay|term paper|research paper|seminar paper|writing|composition|english 101|rhetoric|ESL|"
                    r"IELTS|TOEFL|reflection|literature review|philosophy|psychology"),
          ("lab", r"\blab\b|lab report|laboratory|experiment"),
          ("report", r"report|capstone|course project|semester project|coursework|assignment"),
          ("thesis", r"thesis|dissertation|final year|third year|bachelor")]


def repo_group(repo, qtext):
    qs = [qtext.get(q, "") for q in repo["qids"].split(",")]
    for name, pat in GROUPS:
        if any(re.search(pat, q, re.I) for q in qs):
            return name
    return "other"


def cmd_cards(sset, per_repo, batch, min_rel, quota=None, exclude_reviewed=False):
    base, repos, cands, meta = load(sset)
    why, alive = auto_filter(sset, repos, cands)
    rdir = os.path.join(base, "_review")
    reviewed = set()
    if exclude_reviewed:
        for f in glob.glob(os.path.join(rdir, "decisions_*.tsv")):
            reviewed |= {r["cid"] for r in csv.DictReader(open(f), delimiter="\t")}
        reviewed_repos = {c.split(":")[0] for c in reviewed}
        alive = [c for c in alive if c["cid"] not in reviewed and c["repo_id"] not in reviewed_repos]
    by_repo = collections.defaultdict(list)
    for c in alive:
        by_repo[c["repo_id"]].append(c)
    chosen = []
    for rid, cs in by_repo.items():
        cs.sort(key=lambda c: (-(c["_rel"] >= min_rel), FMT_PREF.get(c["fmt"], 9) > 3, -c["_rel"],
                               -min(c["prose_words"], 8000)))
        for c in cs[:per_repo]:
            if c["_rel"] >= min_rel:
                chosen.append(c)
            else:
                why[c["cid"]] = why[c["cid"]] or "low relevance"
        for c in cs[per_repo:]:
            why[c["cid"]] = why[c["cid"]] or "beyond the per-repository review limit"
    if quota:
        qtext = {r["qid"]: r["query"] for r in csv.DictReader(open(os.path.join(base, "_search", "queries.tsv")),
                                                                delimiter="\t")}
        quotas = dict((k, int(v)) for k, v in (x.split("=") for x in quota.split(",")))
        groups = collections.defaultdict(list)
        for c in chosen:
            groups[repo_group(repos[c["repo_id"]], qtext)].append(c)
        chosen = []
        for g, cs in groups.items():
            cs.sort(key=lambda c: (-c["_rel"], hashlib.sha1(c["cid"].encode()).hexdigest()))
            k = quotas.get(g, 0)
            chosen += cs[:k]
            for c in cs[k:]:
                why[c["cid"]] = why[c["cid"]] or "not selected for review (group quota)"
            print(f"  group {g}: {len(cs)} candidates, {min(k, len(cs))} cards")
    chosen.sort(key=lambda c: (c["repo_id"], c["cid"]))
    os.makedirs(rdir, exist_ok=True)
    first = 1
    if exclude_reviewed:
        old = [int(re.findall(r"\d+", os.path.basename(f))[0]) for f in glob.glob(os.path.join(rdir, "cards_*.txt"))]
        first = max(old + [0]) + 1
    else:
        for f in glob.glob(os.path.join(rdir, "cards_*.txt")):
            os.remove(f)
    for b in range(0, len(chosen), batch):
        with open(os.path.join(rdir, f"cards_{b // batch + first:02d}.txt"), "w") as f:
            for c in chosen[b:b + batch]:
                f.write(card(c, repos[c["repo_id"]]))
    with open(os.path.join(rdir, "auto.tsv" if not exclude_reviewed else f"auto_from_{first:02d}.tsv"), "w") as f:
        f.write("cid\tauto\n")
        for c in cands:
            w = why.get(c["cid"]) or ("reviewed earlier" if c["cid"] in reviewed else "to review")
            f.write(f"{c['cid']}\t{w}\n")
    cnt = collections.Counter((why.get(c["cid"]) or "to review").split(" of ")[0] for c in cands)
    print(f"{len(repos)} repos in map, {len(meta)} extracted, {len(cands)} candidates")
    for k, v in cnt.most_common():
        print(f"  {v:6d} {k}")
    print(f"{len(chosen)} cards in {(len(chosen) + batch - 1) // batch} batches")


# ---------------------------------------------------------------------------------------------- anonymisation

_VOCAB = None


def vocab():
    """Lower-case word forms of ordinary English (words seen in lower case in local human corpora)."""
    global _VOCAB
    if _VOCAB is not None:
        return _VOCAB
    cnt = collections.Counter()
    gb = os.path.join(ROOT, "data", "raw", "ghostbuster-data")
    for sub in ("essay/human", "wp/human"):
        for f in glob.glob(os.path.join(gb, sub, "*.txt"))[:2000]:
            cnt.update(re.findall(r"\b[a-z]+\b", open(f, errors="replace").read()))
    p = os.path.join(ROOT, "data", "raw", "ELLIPSE-Corpus", "ELLIPSE_Final_github_train.csv")
    if os.path.exists(p):
        csv.field_size_limit(10 ** 8)
        for i, r in enumerate(csv.DictReader(open(p, errors="replace"))):
            cnt.update(re.findall(r"\b[a-z]+\b", r.get("full_text", "")))
            if i > 6000:
                break
    _VOCAB = {w for w, n in cnt.items() if n >= 3}
    return _VOCAB


NOT_NAMES = set("""admin administrator user root ubuntu desktop laptop pc owner windows mac macbook student unknown
github git local home author name the and lab report thesis project essay ib physics math maths chemistry biology
computer science extended internal assessment final draft school university college class group team""".split())
LABEL = re.compile(r"^\W*(name|full name|student( name| number| no\.?| id)?|candidate( name| number| no\.?| code)?|"
                   r"authors?|written by|by|submitted (by|to)|prepared (by|for)|presented (by|to)|supervisor|"
                   r"supervised by|teacher|advisor|adviser|instructor|lecturer|professor|prof\.|tutor|mentor|"
                   r"school|college|university|institution|centre|center|class|course|module|unit|session|"
                   r"date( submitted| of submission)?|word count|words|personal code|matriculation|group|team|"
                   r"partners?|lab partners?|section|period|block|grade|year|subject|level|examination session|"
                   r"exam session|supervisor's name|email|e-mail|id)\b\s*(:|-|–|$)", re.I)
ID_PAT = re.compile(r"(?i)\b((candidate|student|session|personal|school|exam(ination)?|registration|matriculation|"
                    r"enrol?lment|centre|center|roll)\s*(number|no\.?|code|id|#|num)\.?\s*[:#\-–]?\s*)"
                    r"([A-Za-z]{0,4}[0-9][A-Za-z0-9\-/]{2,})")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
SCHOOL = re.compile(r"\b((?:[A-Z][\w'’.-]*\s+){1,5})(High School|Secondary School|International School|Grammar School|"
                    r"Sixth Form College|Sixth Form|Senior School|Middle School|Academy|Gymnasium|Lyceum|"
                    r"Collegiate|Preparatory School|Prep School|Day School|Community School)\b")
UNIV = re.compile(r"\b(University of (?:[A-Z][\w'’-]*(?:\s+(?:of\s+)?[A-Z][\w'’-]*){0,3})|"
                  r"(?:[A-Z][\w'’-]*\s+){1,3}(University|College|Institute of Technology|Polytechnic))\b")


def name_lists(c, repo, authors):
    raw = list(authors) + [repo["full_name"].split("/")[0]]
    for n in c.get("names", []):
        if ":" in n and n.split(":", 1)[0] in ("author", "name", "studentname", "candidate", "supervisor"):
            n = n.split(":", 1)[1]
        elif ":" in n:
            continue
        n = re.sub(r"\\[A-Za-z]+\*?", " ", n)
        raw += re.split(r"\\\\|,|;| and |\band\b|&", n)
    phrases, tokens = set(), set()
    V = vocab()
    for n in raw:
        n = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", lambda m: m.group(0).split("@")[0], n)
        n = re.sub(r"[{}()\[\]\"']", " ", n).strip()
        parts = [p for p in re.split(r"[\s._\-0-9]+", n) if p]
        if 2 <= len(parts) <= 5 and all(p[:1].isalpha() for p in parts):
            phrases.add(" ".join(parts))
        if re.fullmatch(r"[A-Za-z0-9_.-]{4,}", n) and n.lower() not in NOT_NAMES:
            phrases.add(n)  # a login or handle as written
        for p in parts:
            if len(p) >= 3 and p.lower() not in NOT_NAMES and p.lower() not in V and p.isalpha():
                tokens.add(p)
    # camelCase / concatenated logins: add the parts too
    for p in list(tokens):
        for q in re.findall(r"[A-Z][a-z]{2,}", p):
            if q.lower() not in V and q.lower() not in NOT_NAMES:
                tokens.add(q)
    return phrases, tokens


def anonymise(paras, phrases, tokens):
    """Drop the title block, contents lines and appendices; replace names, ids, emails and schools."""
    n = len(paras)
    for i, p in enumerate(paras):
        if i >= 0.4 * n and len(p.split()) <= 12 and re.match(r"(?i)^\W*(appendix|appendices)\b", p):
            paras = paras[:i]
            break
    # contents lines ("Introduction ..... 3")
    paras = [p for p in paras if not (len(p.split()) <= 14 and re.search(r"(\.{3,}|\s)\s*\d{1,3}$", p)
                                      and re.search(r"\.{3,}|^\d+(\.\d+)*\.?\s+[A-Z]", p))]
    n = len(paras)
    start = 0
    for i, p in enumerate(paras):
        if len(WORD.findall(p)) >= 25 and re.search(r"[.!?][\"')\]]?(\s|$)", p):
            start = i
            break
    paras = paras[start:]
    n = len(paras)
    out = []
    for i, p in enumerate(paras):
        short = len(p.split()) <= 20
        edge = i < max(15, 0.1 * n) or i >= n - max(6, 0.05 * n)
        if short and edge and LABEL.match(p):
            continue
        if short and i >= n - max(6, 0.05 * n) and re.match(r"(?i)^\W*(signed|signature|sincerely|yours|regards|"
                                                            r"thank you|thanks)\b", p):
            break
        out.append(p)
    text = "\n\n".join(out)
    text = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]", "", text)
    text = EMAIL.sub("[EMAIL]", text)
    text = re.sub(r"https?://\S+", lambda m: "[URL]" if any(t.lower() in m.group(0).lower() for t in tokens | phrases)
                  else m.group(0), text)
    text = ID_PAT.sub(lambda m: m.group(1) + "[ID]", text)
    for ph in sorted(phrases, key=len, reverse=True):
        pat = r"[\s_.\-]+".join(re.escape(x) for x in re.split(r"[\s_.\-]+", ph) if x)
        if pat:
            text = re.sub(r"(?i)(?<![\w])" + pat + r"(?![\w])", "[NAME]", text)
    for t in sorted(tokens, key=len, reverse=True):
        text = re.sub(r"(?<![\w])(" + re.escape(t) + "|" + re.escape(t.upper()) + r")(?![\w])", "[NAME]", text)
        text = re.sub(r"(?<![\w])" + re.escape(t) + r"(?=\w)", "[NAME]", text) if False else text
    # people addressed with an honorific (clients, teachers, supervisors)
    text = re.sub(r"\b(Mr|Mrs|Ms|Miss|Mx|Dr|Prof)(\.?\s+)(?!\[)([A-Z][a-z'’-]+)(\s+[A-Z][a-z'’-]+)?",
                  lambda m: m.group(1) + m.group(2) + "[NAME]", text)
    text = re.sub(r"\[NAME\](\s+\[NAME\])+", "[NAME]", text)
    text = SCHOOL.sub("[SCHOOL]", text)
    # universities/colleges only in the first and last part of the document (title page, declarations)
    head, tail = text[:1500], text[-800:] if len(text) > 2300 else ""
    head = UNIV.sub("[SCHOOL]", head)
    if tail:
        tail = UNIV.sub("[SCHOOL]", tail)
        text = head + text[1500:-800] + tail
    else:
        text = head + text[1500:]
    # long digit strings at the start or end (student numbers)
    text = re.sub(r"(?<![\w.,])\d{7,12}(?![\w.,])", "[ID]", text[:1500]) + text[1500:]
    return text


def redact_repo_name(text, name):
    """Replace a distinctive repository name (project/product names) with [PROJECT]; ordinary topic words stay."""
    parts = [x for x in re.split(r"[-_. ]+|(?<=[a-z])(?=[A-Z])", name) if x]
    forms = {name, "".join(parts), "-".join(parts), "_".join(parts)}
    compound = len(parts) >= 2 or bool(re.search(r"\d", name))
    if not compound:
        return text  # a single word (a topic or a person the work is about) is not identifying on its own
    for f in sorted(forms, key=len, reverse=True):
        if len(f) >= 4:
            text = re.sub(r"(?i)(?<![\w])" + re.escape(f) + r"(?![\w])", "[PROJECT]", text)
    return text


def prose_words(text):
    n = 0
    for p in text.split("\n\n"):
        w = WORD.findall(p)
        chars = re.sub(r"\s", "", p)
        alpha = sum(ch.isalpha() for ch in chars) / max(1, len(chars))
        if len(w) >= 20 and alpha >= 0.72 and re.search(r"[.!?][\"')\]]?(\s|$)", p):
            n += len(w)
    return n


def session_year(text, fallback):
    m = re.search(r"(?i)\b(may|november|nov)\s*(20[012]\d)\b.{0,40}\b(session|examination|exam)", text[:3000])
    m = m or re.search(r"(?i)\b(session|examination|exam)\s*:?\s*(may|november|nov)\s*(20[012]\d)", text[:3000])
    if m:
        return int(re.findall(r"20[012]\d", m.group(0))[0])
    return fallback


def norm_subject(s):
    s = " ".join(s.split())
    keep = re.search(r"\(([^)]*commentary[^)]*)\)", s, re.I)
    base = re.sub(r"\s*\([^)]*\)", "", s).strip()
    if base.lower().startswith("extended essay") or base.lower().startswith("ee "):
        base = re.sub(r"(?i)^.*?\(", "", s).rstrip(")") if "(" in s else base
    return base + (f" ({keep.group(1)})" if keep else "")


def cmd_build(sset, post_max, min_prose=300, max_docs=None, cluster_cap=None):
    base, repos, cands, meta = load(sset)
    byc = {c["cid"]: c for c in cands}
    dec = {}
    for f in sorted(glob.glob(os.path.join(base, "_review", "decisions_*.tsv"))):
        for r in csv.DictReader(open(f), delimiter="\t"):
            if r.get("cid") in byc:
                dec[r["cid"]] = r
    acc = [byc[k] for k, r in dec.items() if r["decision"].strip().lower() == "accept"]
    for c in acc:
        c["_pre"] = is_pre(c, repos[c["repo_id"]]) and (sset == "ib" or repos[c["repo_id"]]["pushed_at"][:10] < CUT)
    dt_pref = {"EE": 0, "TOK": 1, "IA": 2}
    rank = lambda c: (not c["_pre"], dt_pref.get(dec[c["cid"]].get("doc_type", "").strip(), 3),
                      FMT_PREF.get(c["fmt"], 9), -min(c["prose_words"], 6000))
    acc.sort(key=rank)
    post_note = ""
    if sset == "ib" and post_max is not None:
        # post-2022 documents (authorship unknown): one per owner, >= 600 prose words, then a fixed hash order
        post_owner, post_ok = set(), []
        for c in acc:
            if c["_pre"]:
                continue
            owner = repos[c["repo_id"]]["full_name"].split("/")[0].lower()
            if owner in post_owner or c["prose_words"] < 600:
                continue
            post_owner.add(owner)
            post_ok.append(c)
        post_ok.sort(key=lambda c: hashlib.sha1(c["cid"].encode()).hexdigest())
        keep_post = {c["cid"] for c in post_ok[:post_max]}
        n_post = sum(not c["_pre"] for c in acc)
        acc = [c for c in acc if c["_pre"] or c["cid"] in keep_post]
        post_note = (f"post-2022: {len(keep_post)} kept of {n_post} accepted ({len(post_ok)} eligible: one per owner, "
                     f">= 600 prose words; fixed hash order)")
        print(post_note)
    per_repo, per_owner = collections.Counter(), collections.Counter()
    picked, drop = [], collections.Counter()
    for c in acc:
        repo = repos[c["repo_id"]]
        owner = repo["full_name"].split("/")[0].lower()
        if per_repo[c["repo_id"]] >= 2 or per_owner[owner] >= 2:
            drop["more than 2 per repository/owner"] += 1
            continue
        phrases, tokens = name_lists(c, repo, meta[c["repo_id"]]["authors"])
        extra = [x.strip() for x in (dec[c["cid"]].get("names") or "").split(";") if x.strip()]
        for x in extra:
            phrases.add(x)
            for p in re.split(r"[\s\-_.,/]+", x):
                if len(p) >= 3 and p.isalpha() and p.lower() not in NOT_NAMES and p.lower() not in (
                        "school", "college", "academy", "international", "high", "university", "the", "mr", "mrs",
                        "ms", "dr", "miss", "sir"):
                    tokens.add(p)
        paras = c["paras"]
        d0 = dec[c["cid"]]
        try:
            a0 = int((d0.get("start_at") or "P0").strip().lstrip("Pp") or 0)
            a1 = int((d0.get("end_at") or f"P{len(paras) - 1}").strip().lstrip("Pp") or len(paras) - 1)
            paras = paras[a0:a1 + 1]
        except ValueError:
            pass
        text = anonymise(paras, phrases, tokens)
        text = redact_repo_name(text, repo["full_name"].split("/", 1)[1])
        pw = prose_words(text)
        if pw < min_prose:
            drop[f"under {min_prose} prose words after anonymisation"] += 1
            continue
        per_repo[c["repo_id"]] += 1
        per_owner[owner] += 1
        pre = c["_pre"]
        ev = c["author_date"][:10] if pre else c["committer_date"][:10]
        year = int(ev[:4])
        if sset == "ib":
            year = session_year(text, year)
        picked.append({"c": c, "text": text, "pre": pre, "ev": ev, "year": year, "pw": pw,
                       "doc_type": dec[c["cid"]].get("doc_type", "").strip(),
                       "subject": norm_subject(dec[c["cid"]].get("subject", "")),
                       "level": (dec[c["cid"]].get("level") or "").strip()})
    if cluster_cap is not None:
        # one course's near-template lab write-ups (many students, same tasks): keep at most cluster_cap
        cl = [d for d in picked if re.search(r"ieng6|cse ?15l", d["text"], re.I)]
        cl.sort(key=lambda d: hashlib.sha1(d["c"]["cid"].encode()).hexdigest())
        gone = {id(d) for d in cl[cluster_cap:]}
        if gone:
            drop["same-course template lab write-ups beyond the cap"] += len(gone)
        picked = [d for d in picked if id(d) not in gone]
    if max_docs is not None and len(picked) > max_docs:
        # balance disciplines: every non-computing document, then computing ones in a fixed hash order
        cs = [d for d in picked if re.match(r"(?i)computer|computing|software|data science|information", d["subject"])]
        other = [d for d in picked if not re.match(r"(?i)computer|computing|software|data science|information",
                                                   d["subject"])]
        cs.sort(key=lambda d: hashlib.sha1(d["c"]["cid"].encode()).hexdigest())
        keep = max(0, max_docs - len(other))
        drop["computing documents beyond the size target"] += len(cs) - keep
        picked = other + cs[:keep]
    # stable anonymised order: pre-ChatGPT first, then by evidence date, then a hash
    picked.sort(key=lambda d: (not d["pre"], d["ev"], hashlib.sha1(d["c"]["cid"].encode()).hexdigest()))
    ddir = os.path.join(base, "docs")
    os.makedirs(ddir, exist_ok=True)
    for f in glob.glob(os.path.join(ddir, "*.json")):
        os.remove(f)
    rows = []
    for i, d in enumerate(picked, 1):
        c = d["c"]
        repo = repos[c["repo_id"]]
        if sset == "ib":
            did, fn = f"IB document {i:03d}", f"ib_{i:04d}.json"
        else:
            did, fn = f"student writing {i:04d}", f"sa_{i:04d}.json"
        doc = {"id": did, "text": d["text"], "doc_type": d["doc_type"], "subject": d["subject"], "year": d["year"],
               "pre_chatgpt": d["pre"], "evidence_date": d["ev"], "n_words": len(WORD.findall(d["text"])),
               "prose_words": d["pw"], "format": c["fmt"]}
        if d["level"]:
            doc["level"] = d["level"]
        with open(os.path.join(ddir, fn), "w") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        rows.append([did, repo["html_url"], c["commit"], c["path"] if len(c["files"]) == 1 else
                     c["path"] + " (+" + ",".join(p for p in c["files"] if p != c["path"]) + ")",
                     c["author_date"], c["committer_date"], repo["created_at"], repo["pushed_at"], repo["license"],
                     c["cid"]])
    # private sources: replace this set's rows
    ppath = os.path.join(ROOT, "data", "raw", "_private_sources.tsv")
    hdr = ["id", "repository_url", "commit", "path", "author_date", "committer_date", "repo_created", "repo_pushed",
           "licence", "candidate"]
    old = []
    if os.path.exists(ppath):
        old = [r for r in csv.reader(open(ppath), delimiter="\t")][1:]
    prefix = "IB document" if sset == "ib" else "student writing"
    old = [r for r in old if not r[0].startswith(prefix)]
    with open(ppath + ".new", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(hdr)
        for r in old + rows:
            w.writerow(r)
    os.replace(ppath + ".new", ppath)
    lic = collections.Counter(repos[d["c"]["repo_id"]]["license"] for d in picked)
    nrepo = len({d["c"]["repo_id"] for d in picked})
    lic_repo = collections.Counter()
    for rid in {d["c"]["repo_id"] for d in picked}:
        lic_repo[repos[rid]["license"]] += 1
    st = {"n_docs": len(picked), "n_pre": sum(d["pre"] for d in picked), "n_post": sum(not d["pre"] for d in picked),
          "n_repos": nrepo, "licence_by_repo": dict(lic_repo),
          "evidence_range_pre": [min((d["ev"] for d in picked if d["pre"]), default=None),
                                 max((d["ev"] for d in picked if d["pre"]), default=None)],
          "evidence_range_post": [min((d["ev"] for d in picked if not d["pre"]), default=None),
                                  max((d["ev"] for d in picked if not d["pre"]), default=None)],
          "doc_type": dict(collections.Counter(d["doc_type"] for d in picked).most_common()),
          "subject": dict(collections.Counter(d["subject"] for d in picked).most_common()),
          "format": dict(collections.Counter(d["c"]["fmt"] for d in picked).most_common()),
          "level": dict(collections.Counter(d["level"] or "-" for d in picked).most_common()),
          "year": dict(sorted(collections.Counter(d["year"] for d in picked).items())),
          "dropped_at_build": dict(drop),
          "review": dict(collections.Counter(r["decision"].strip().lower() + ": " +
                                             (r.get("reason") or "").strip().lower()[:50]
                                             for r in dec.values()).most_common()),
          "params": {"post_max": post_max, "min_prose": min_prose, "max_docs": max_docs, "cluster_cap": cluster_cap,
                     "post_note": post_note},
          "n_words_median": sorted(len(WORD.findall(d["text"])) for d in picked)[len(picked) // 2] if picked else 0}
    with open(os.path.join(base, "_build_stats.json"), "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps({k: v for k, v in st.items() if k != "review"}, indent=1))


REASONS = [("duplicate", r"duplicate|draft|same (doc|work)|copy of|version of"),
           ("AI-written or chatbot material", r"\bai\b|llm|chatbot|generated|prompt"),
           ("software README/documentation", r"readme|software|documentation|docs\b|licen[cs]e|spec\b|api|code"),
           ("teacher/official material (handouts, guides, exams, rubrics)", r"teacher|ibo|handout|guide|exam|rubric|"
                                                                            r"worksheet|criteria|syllabus|lesson|"
                                                                            r"instructor|assignment sheet|lab manual"),
           ("study notes or lecture notes", r"notes?\b|flashcard|summar|revision|textbook|lecture"),
           ("not student coursework (research/professional/web text)", r"not ib|not student|research|paper|"
                                                                        r"professional|blog|website|book|article|"
                                                                        r"university|preprint|not coursework"),
           ("too little prose (tables, lists, code, outline)", r"too little|short|table|list|outline|bullet|"
                                                                 r"incomplete|fragment"),
           ("garbled extraction", r"garbl|unreadable|spac|glyph|extraction"),
           ("non-English or machine-translated", r"english|translat|spanish|chinese|german|french|language"),
           ("copied source material or transcripts", r"copied|transcript|interview|quote"),
           ("template or boilerplate", r"template|boilerplate|placeholder|lorem")]


def reason_group(r):
    r = (r or "").lower()
    for name, pat in REASONS:
        if re.search(pat, r):
            return name
    return "other"


def cmd_report(sset):
    """Write data/raw/<set>/SEARCH.md from the search, clone, extraction, review and build records."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import coursework_clone as cc
    base = os.path.join(ROOT, "data", "raw", sset)
    q = list(csv.DictReader(open(os.path.join(base, "_search", "queries.tsv")), delimiter="\t"))
    hits = cc.load_hits(os.path.join(base, "_search", "hits.jsonl"))
    pre = collections.Counter(cc.prefilter(h, 400_000) or "kept" for h in hits.values())
    status = collections.Counter()
    for line in open(os.path.join(base, "_clone_status.tsv")):
        st = line.split("\t")[1]
        status["ok" if st.startswith("ok") else "failed"] += 1
    autos = sorted(glob.glob(os.path.join(base, "_review", "auto_from_*.tsv"))) or [os.path.join(base, "_review",
                                                                                                "auto.tsv")]
    dec = {}
    for f in sorted(glob.glob(os.path.join(base, "_review", "decisions_*.tsv"))):
        for r in csv.DictReader(open(f), delimiter="\t"):
            dec[r["cid"]] = r
    auto = collections.Counter()
    for r in csv.DictReader(open(autos[-1]), delimiter="\t"):
        lab = r["auto"].split(" of ")[0]
        if r["cid"] in dec:
            lab = "reviewed (cards)"
        elif lab in ("to review", "reviewed earlier"):
            lab = "beyond the per-repository review limit"
        auto[lab] += 1
    only = os.path.join(base, "_search", "clone_list.txt")
    n_only_excluded = 0
    if os.path.exists(only):
        sel = {l.strip() for l in open(only) if l.strip()}
        n_only_excluded = sum(1 for k, h in hits.items() if k not in sel and not cc.prefilter(h, 400_000))
    cloned_ids = set()
    for line in open(os.path.join(base, "_clone_status.tsv")):
        if line.split("\t")[1].startswith("ok"):
            cloned_ids.add(line.split("\t")[0])
    n_kept = pre.get("kept", 0)
    n_not_cloned = n_kept - n_only_excluded - len(cloned_ids)
    acc = sum(r["decision"].strip().lower() == "accept" for r in dec.values())
    rej = collections.Counter(reason_group(r.get("reason")) for r in dec.values()
                              if r["decision"].strip().lower() != "accept")
    st = json.load(open(os.path.join(base, "_build_stats.json")))
    ncand = sum(auto.values())
    name = {"ib": "public IB documents (IAs, EEs, TOK essays)",
            "student_academic": "pre-ChatGPT student writing"}[sset]
    L = [f"# Search record: {name}", "",
         "Private record (git-ignored). Repository names, URLs and commits are in `_repos.tsv` and "
         "`../_private_sources.tsv`; this file names none.", "",
         "## Method", "",
         "- GitHub repository search (REST `search/repositories`, 100 per page, at most 1000 hits per query), used only "
         "to get repository names (`scripts/coursework_search.py`). Queries with 1001-4000 hits were split by "
         "repository creation date until each part fitted; broader ones keep GitHub's 1000 best matches. Forks are "
         "not returned by repository search.",
         "- Metadata pre-filter, then `git clone --filter=blob:none --no-checkout` into anonymised directories "
         "`repo_NNNN` (`scripts/coursework_clone.py`). Nothing from the clones was checked out, built or executed.",
         "- Text extraction from git objects (`scripts/coursework_extract.py`): the version at the last commit "
         "before 2022-11-30" + (" and, for files added or changed later, the current version" if sset == "ib" else "")
         + "; LaTeX, Markdown, text, .docx and .pdf.",
         "- Automatic filters, review cards and build (`scripts/coursework_build.py`): >= 300 prose words, English, "
         "no template text, near-duplicates by 8-word shingles (50%), then a reading of each card (excerpts) by a "
         "reviewer model with accept/reject decisions, then at most 2 documents per repository and per owner, "
         "anonymisation and the final word-count check.", "",
         "## Queries", "", "| id | query | search date | total hits | fetched | parts |", "|---|---|---|---|---|---|"]
    for r in q:
        L.append(f"| {r['qid']} | `{r['query']}` | {r['search_date']} | {r['total_count']} | {r['fetched']} | "
                 f"{r['parts']} |")
    L += ["", "## Repositories", "",
          f"- Hits: {sum(int(r['fetched']) for r in q)} (query, repository) pairs, {len(hits)} unique repositories.",
          "- Metadata pre-filter: " + ", ".join(f"{k}: {v}" for k, v in pre.most_common()) + ".",
          f"- Cloned: {len(cloned_ids)} ok, {status['failed']} failed"
          + (f"; {n_only_excluded} excluded before cloning because their only hit was the `\"OCR\"` query (optical "
             f"character recognition, not the exam board)" if n_only_excluded else "")
          + (f"; {n_not_cloned} not cloned: cloning was stopped once enough documents had been accepted (disk limit)"
             if n_not_cloned > 0 else "") + ".",
          "- Clones were deleted after extraction (disk limit); the extracted candidates (`_cand/`) keep the text and "
          "the git evidence.", "",
          "## Candidates and automatic filters", "",
          f"- {ncand} candidate documents (files or LaTeX roots with >= 250 prose words and some English) from the "
          f"cloned repositories. Review cards: at most one (student set) or three (IB) per repository, ranked by "
          f"coursework signals" + (" with quotas per query group (lab, school, thesis, report, essay)"
                                   if sset == "student_academic" else "") + ".", ""]
    for k, v in auto.most_common():
        L.append(f"  - {k}: {v}")
    L += ["", "## Review", "", f"- {len(dec)} cards reviewed: {acc} accepted, {len(dec) - acc} rejected.",
          "- Rejections by reason (grouped from the reviewer's notes):", ""]
    for k, v in rej.most_common():
        L.append(f"  - {k}: {v}")
    L += ["", "## Build", "",
          f"- Dropped at build: " + (", ".join(f"{k}: {v}" for k, v in st["dropped_at_build"].items()) or "none")
          + ".",
          f"- Documents: {st['n_docs']} from {st['n_repos']} repositories (pre-ChatGPT {st['n_pre']}, post-2022 "
          f"{st['n_post']}).",
          f"- Evidence dates: pre-ChatGPT {st['evidence_range_pre'][0]} to {st['evidence_range_pre'][1]}"
          + (f"; post-2022 {st['evidence_range_post'][0]} to {st['evidence_range_post'][1]}" if st["n_post"] else "")
          + ".",
          "- Licences (per repository): " + ", ".join(f"{k}: {v}" for k, v in sorted(
              st["licence_by_repo"].items(), key=lambda kv: -kv[1])) + ".",
          "- doc_type: " + ", ".join(f"{k} {v}" for k, v in st["doc_type"].items()) + ".",
          "- subject: " + ", ".join(f"{k} {v}" for k, v in st["subject"].items()) + ".",
          "- format: " + ", ".join(f"{k} {v}" for k, v in st["format"].items()) + ".",
          "- year: " + ", ".join(f"{k} {v}" for k, v in st["year"].items()) + ".",
          f"- Median length: {st['n_words_median']} words.",
          f"- Build parameters: minimum prose words {st['params']['min_prose']}"
          + (f"; {st['params']['post_note']}" if st['params'].get('post_note') else "")
          + (f"; same-course template lab write-ups capped at {st['params']['cluster_cap']}"
             if st['params'].get('cluster_cap') is not None else "")
          + (f"; size target {st['params']['max_docs']} (all non-computing documents kept, computing ones sampled in "
             f"a fixed hash order)" if st['params'].get('max_docs') else "") + ".", ""]
    with open(os.path.join(base, "SEARCH.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L[-12:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cards", "build", "report"])
    ap.add_argument("set", choices=["student_academic", "ib"])
    ap.add_argument("--per-repo", type=int, default=3)
    ap.add_argument("--batch", type=int, default=60)
    ap.add_argument("--min-rel", type=int, default=0)
    ap.add_argument("--quota", help="student set: cards per search group, e.g. lab=250,school=200")
    ap.add_argument("--exclude-reviewed", action="store_true", help="add cards only for repositories not yet reviewed")
    ap.add_argument("--post-max", type=int, default=None, help="IB: at most this many post-2022 documents")
    ap.add_argument("--min-prose", type=int, default=300, help="minimum prose words after anonymisation")
    ap.add_argument("--max-docs", type=int, default=None, help="size target (computing documents are sampled)")
    ap.add_argument("--cluster-cap", type=int, default=None, help="cap on one course's template lab write-ups")
    a = ap.parse_args()
    if a.cmd == "cards":
        cmd_cards(a.set, a.per_repo, a.batch, a.min_rel, a.quota, a.exclude_reviewed)
    elif a.cmd == "build":
        cmd_build(a.set, a.post_max, a.min_prose, a.max_docs, a.cluster_cap)
    else:
        cmd_report(a.set)


if __name__ == "__main__":
    main()

"""Extract candidate documents from the cloned coursework repositories (REBUILD.md 6.5).

For each data/raw/<set>/repo_NNNN (coursework_clone.py), files are read as data from git objects (never checked out,
never executed or compiled):
  * the version at the last commit before 2022-11-30 on the default branch ("pre"), and
  * for the IB set also the current version of files added or changed after that date ("post").
Formats: LaTeX (.tex; comments, preamble, maths, floats, listings, title page and bibliography dropped; \\input and
\\include resolved inside the repository), Markdown/R Markdown, plain text, reStructuredText/Org (as text),
.docx (python-docx, body paragraphs only) and .pdf (pypdf, in a worker process with a time limit).

Writes data/raw/<set>/_cand/<repo_id>.json: a list of candidates with the extracted paragraphs, prose statistics,
heuristic flags and git-date evidence. coursework_build.py turns reviewed candidates into documents.

  .venv/bin/python -I scripts/coursework_extract.py ib [--jobs 6] [--repos repo_0001,repo_0002]
"""
import argparse
import collections
import concurrent.futures as cf
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUTOFF = "2022-11-30T00:00:00Z"
ENV = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="/bin/false",
           GCM_INTERACTIVE="never")
NOLAZY = dict(ENV, GIT_NO_LAZY_FETCH="1")
GITCFG = ["-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never", "-c", "core.fsmonitor=false"]

EXTS = {".tex", ".md", ".markdown", ".txt", ".rst", ".docx", ".pdf", ".rmd", ".org", ".ltx"}
SKIPDIR = re.compile(r"(^|/)(node_modules|vendor|venv|\.venv|env|site-packages|\.github|__pycache__|dist|lib|libs|"
                     r"packages|bower_components|third[_-]?party|external|deps|\.vscode|\.idea|target|bin|obj|"
                     r"_minted[^/]*|texmf|\.cache)(/|$)", re.I)
SKIPNAME = re.compile(r"^(license|licence|copying|changelog|changes|contributing|code_of_conduct|requirements|"
                      r"security|authors|notice|todo|install|history|news|citation|funding|support|"
                      r"robots|cmakelists|makefile|readme_template)(\.|$)", re.I)
SKIPPATH = re.compile(r"(templat|example|sample|lorem|rubric|handout|syllabus|slides?\b|beamer|poster|presentation|"
                      r"resume|\bcv\b|cover.?letter|lecture|cheat.?sheet|guideline|instruction|marking.?scheme|"
                      r"mark.?scheme|spec(ification)?s?\.pdf|past.?papers?|textbook|datasheet|manual)", re.I)
LIMITS = {".pdf": (20_000, 25_000_000), ".docx": (6_000, 15_000_000)}
TEXT_LIMITS = (1_200, 1_500_000)


# ---------------------------------------------------------------------------------------------------------------- git

def git(d, *args, inp=None, timeout=300):
    r = subprocess.run(["git", *GITCFG, "-C", d, *args], env=ENV, input=inp, capture_output=True, timeout=timeout,
                       stdin=None if inp is not None else subprocess.DEVNULL)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace").strip()[:300])
    return r.stdout


def ls_tree(d, ref):
    out = git(d, "ls-tree", "-r", "-z", ref)  # no -l: sizes would make a partial clone fetch every blob
    files = []
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, typ, oid = meta.split()
        if typ != b"blob" or mode == b"120000":
            continue
        files.append({"path": path.decode("utf-8", "replace"), "oid": oid.decode()})
    return files


def missing(d, oids):
    r = subprocess.run(["git", *GITCFG, "-C", d, "cat-file", "--batch-check"], env=NOLAZY,
                       input=("\n".join(oids) + "\n").encode(), capture_output=True, timeout=600)
    return [l.split()[0].decode() for l in r.stdout.splitlines() if l.endswith(b" missing")]


def fetch_blobs(d, oids):
    """Fetch the missing blobs of a partial clone in a few requests (never one request per blob)."""
    oids = sorted(set(oids))
    if not oids:
        return
    todo = missing(d, oids)
    for size in (200, 25, 5):
        if not todo:
            return
        for i in range(0, len(todo), size):
            part = todo[i:i + size]
            try:
                git(d, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin", "--no-tags",
                    "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none", "--stdin",
                    inp=("\n".join(part) + "\n").encode(), timeout=900)
            except Exception:
                pass
        todo = missing(d, todo)


def read_blobs(d, oids):
    """Return {oid: bytes} using one `git cat-file --batch`."""
    if not oids:
        return {}
    r = subprocess.run(["git", *GITCFG, "-C", d, "cat-file", "--batch"], env=NOLAZY,
                       input=("\n".join(oids) + "\n").encode(), capture_output=True, timeout=1800)
    out, res, i = r.stdout, {}, 0
    while i < len(out):
        j = out.index(b"\n", i)
        hdr = out[i:j].split()
        if len(hdr) == 2 and hdr[1] == b"missing":
            i = j + 1
            continue
        oid, size = hdr[0].decode(), int(hdr[2])
        res[oid] = out[j + 1:j + 1 + size]
        i = j + 1 + size + 1
    return res


def last_commit(d, ref, paths):
    """Latest commit reachable from ref that touched any of paths: (hash, author ISO, committer ISO)."""
    out = git(d, "log", "-1", "--no-renames", "--format=%H%x09%aI%x09%cI", ref, "--", *paths).decode().strip()
    if not out:
        return None
    h, a, c = out.split("\t")
    return h, a, c


def first_commit(d, ref, path):
    out = git(d, "log", "--no-renames", "--diff-filter=A", "--format=%H%x09%aI%x09%cI", ref, "--", path).decode().strip()
    if not out:
        return None
    return tuple(out.splitlines()[-1].split("\t"))


def author_names(d):
    out = git(d, "log", "--all", "--format=%an%x09%ae%x09%cn%x09%ce").decode("utf-8", "replace")
    names = set()
    for line in out.splitlines():
        for x in line.split("\t"):
            x = x.strip()
            if x and x.lower() not in ("github", "noreply@github.com", "github action", "web-flow"):
                names.add(x)
    return sorted(names)


# -------------------------------------------------------------------------------------------------------- text utils

def dec(b):
    for enc in ("utf-8", "utf-16"):
        try:
            s = b.decode(enc)
            if enc == "utf-16" and not b.startswith((b"\xff\xfe", b"\xfe\xff")):
                continue
            return s.lstrip("\ufeff")
        except UnicodeDecodeError:
            pass
    return b.decode("latin-1")


WORD = re.compile(r"[A-Za-z\u00C0-\u024F]+(?:['\u2019][A-Za-z]+)?")
STOP = set("""the of and to a in is that for it as was with be by on not he i this are or his from at which but have
an they you were her she there been their one all we can has more if will would so what when who them no its out
also into than these other some our may only could then such about those our its these how most between however
because both each through during over while should after where very""".split())
BACKMATTER = re.compile(r"^\s*(#+\s*)?((\d+(\.\d+)*\.?|[IVX]+\.)\s*)?(references?( cited)?|bibliography|works cited|"
                        r"sources( cited)?|citations|reference list|literature cited|works consulted|endnotes)\s*:?\s*$",
                        re.I)
SKIPSECT = re.compile(r"^\s*(#+\s*)?((\d+(\.\d+)*\.?)\s*)?(acknowledge?ments?|dedication|declaration|"
                      r"declaration of (authorship|originality)|statement of (originality|authorship)|"
                      r"table of contents|contents|list of (figures|tables|abbreviations)|"
                      r"appendix|appendices)\s*:?\s*$", re.I)


def tidy(p):
    p = re.sub(r"[ \t\u00a0]+", " ", p)
    p = re.sub(r" ([.,;:!?)])", r"\1", p)
    p = re.sub(r"\( ", "(", p)
    p = re.sub(r"\(\s*\)", "", p)
    p = re.sub(r"\[\s*\]", "", p)
    p = re.sub(r" {2,}", " ", p)
    return p.strip()


def cut_backmatter(paras):
    """Drop a reference list and skip acknowledgement/declaration/contents/appendix sections."""
    out, skipping = [], False
    for p in paras:
        if BACKMATTER.match(p):
            break
        if SKIPSECT.match(p):
            skipping = True
            continue
        if skipping:
            # a heading-like short line ends the skipped section
            if len(p.split()) <= 10 and not p.rstrip().endswith((".", ",", ";")) and not re.match(r"^\W*\d+\W*$", p):
                if not SKIPSECT.match(p):
                    skipping = False
                    out.append(p)
            continue
        out.append(p)
    return out


def trim_tail(paras):
    """Drop a reference list that has no clean heading: trailing citation-like paragraphs."""
    n = len(paras)
    for i, p in enumerate(paras):
        if i >= 0.5 * n and re.match(r"(?i)^\W*(references?|bibliography|works cited|sources cited|reference list|"
                                     r"literature cited|works consulted)\b\W", p) and CITE.search(p):
            paras = paras[:i]
            break
    while paras:
        p = paras[-1]
        listed = re.match(r"^\s*(\[\d+\]|\d+\.|•|-|\*)\s", p)
        plain = not re.search(r"\b(I|we|this|that|which|because|therefore|however)\b", p)
        if CITE.search(p) and (listed or plain):
            paras.pop()
            continue
        if len(p.split()) <= 3:
            paras.pop()
            continue
        break
    return paras


def stats(paras):
    text = "\n\n".join(paras)
    words = WORD.findall(text)
    n = len(words)
    prose = 0
    for p in paras:
        w = WORD.findall(p)
        chars = re.sub(r"\s", "", p)
        alpha = sum(c.isalpha() for c in chars) / max(1, len(chars))
        if len(w) >= 20 and alpha >= 0.72 and re.search(r"[.!?][\"')\]]?(\s|$)", p):
            prose += len(w)
    sw = sum(1 for w in words if w.lower() in STOP) / max(1, n)
    low = text.lower()

    def rate(pats):
        return round(1000 * sum(len(re.findall(p, low)) for p in pats) / max(1, n), 2)

    flags = {
        "template": rate([r"lorem ipsum", r"your name", r"insert (your|the) ", r"this template", r"replace this",
                          r"author name", r"student name", r"blindtext", r"write (your|the) .{0,20}here",
                          r"\[your ", r"placeholder", r"dolor sit amet"]),
        "handout": rate([r"\byou will\b", r"\byou should\b", r"\byour task\b", r"\bdue (date|by)\b", r"\bmarks?\]",
                         r"\(\d+ (points|marks)\)", r"\bstudents (will|should|must)\b", r"\bsubmit\b", r"\brubric\b",
                         r"\bdeadline\b", r"\bgrading\b"]),
        "software": rate([r"\binstall", r"\bnpm\b", r"pip install", r"\busage\b", r"\bclone\b", r"\brepository\b",
                          r"\bapi\b", r"\bconfig", r"\bdependenc", r"\bcommand line\b", r"\bfork\b", r"\bpull request"]),
        "lecture": rate([r"\blecture\b", r"\bin this lecture\b", r"\btoday we\b", r"\bexercise \d", r"\bproblem \d",
                         r"\bhomework\b"]),
        "first_person": rate([r"\bi\b", r"\bmy\b", r"\bwe\b", r"\bour\b"]),
    }
    return {"n_words": n, "prose_words": prose, "stop_ratio": round(sw, 3), "flags": flags}


# --------------------------------------------------------------------------------------------------------- LaTeX

DROP_ENVS = ["figure", "table", "tabular", "tabularx", "tabulary", "longtable", "equation", "align", "alignat",
             "gather", "multline", "eqnarray", "displaymath", "math", "split", "cases", "array", "matrix", "pmatrix",
             "bmatrix", "lstlisting", "verbatim", "Verbatim", "minted", "algorithm", "algorithmic", "algorithm2e",
             "tikzpicture", "titlepage", "thebibliography", "comment", "wrapfigure", "subfigure", "sidewaystable",
             "sidewaysfigure", "pgfpicture", "circuitikz", "picture", "forest", "python", "code", "sourcecode",
             "lstinputlisting", "mdframed", "tcolorbox", "center", "flushright", "flushleft", "multicols\\*?",
             "landscape", "appendices", "subappendices", "titlingpage", "abstract\\*?__never", "minipage", "axis",
             "flalign", "IEEEeqnarray", "dmath", "tabbing", "frame", "columns", "small", "footnotesize", "scriptsize",
             "spacing\\*?__never", "SCfigure", "listing", "filecontents\\*?", "bibliography", "references",
             "theglossary", "acknowledgements?", "acknowledgments?", "declaration", "dedication"]
INCLUDE = re.compile(r"\\(?:input|include|subfile|subimport\*?\{[^}]*\}|import\*?\{[^}]*\}|inputminted\{[^}]*\})"
                     r"\s*\{([^}]+)\}")
GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "theta": "θ", "lambda": "λ",
         "mu": "μ", "pi": "π", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω", "rho": "ρ", "Delta": "Δ",
         "Omega": "Ω", "eta": "η", "chi": "χ", "nu": "ν", "kappa": "κ", "Sigma": "Σ", "Phi": "Φ", "psi": "ψ"}
KEEPARG = {"textbf", "textit", "emph", "underline", "texttt", "textsc", "textrm", "textsf", "textup", "textmd",
           "mbox", "hbox", "text", "uline", "textnormal", "enquote", "mintinline_", "hl", "ul", "mathrm", "mathit",
           "small", "large", "Large", "textsl", "hyperlink_", "sout", "textsuperscript", "textsubscript", "q", "qq",
           "foreignlanguage_", "say", "chapter", "section", "subsection", "subsubsection", "paragraph",
           "subparagraph", "chapter*", "section*", "subsection*", "subsubsection*", "paragraph*", "item",
           "textcolor_", "colorbox_", "fbox", "framebox", "makebox", "acrshort", "acrlong", "acrfull", "acs", "acl",
           "acf", "ac", "gls", "Gls", "glspl", "SI_", "si", "num", "unit", "qty", "ce", "abstract"}
DROPARG = {"cite", "citep", "citet", "citeauthor", "citeyear", "parencite", "textcite", "autocite", "footcite",
           "nocite", "ref", "eqref", "autoref", "cref", "Cref", "pageref", "label", "index", "footnote",
           "footnotetext", "includegraphics", "vspace", "hspace", "vskip", "hskip", "bibliography",
           "bibliographystyle", "printbibliography", "addbibresource", "caption", "captionof", "url", "title",
           "author", "date", "affiliation", "institute", "address", "email", "thanks", "markboth", "markright",
           "pagestyle", "thispagestyle", "pagenumbering", "setcounter", "addtocounter", "setlength", "addtolength",
           "newcommand", "renewcommand", "providecommand", "newenvironment", "renewenvironment", "def", "let",
           "usepackage", "documentclass", "graphicspath", "geometry", "hypersetup", "lstset", "definecolor",
           "fancyhead", "fancyfoot", "lhead", "chead", "rhead", "lfoot", "cfoot", "rfoot", "input", "include",
           "subfile", "addcontentsline", "tableofcontents", "listoffigures", "listoftables", "maketitle", "color",
           "fontsize", "selectfont", "linespread", "doublespacing", "onehalfspacing", "singlespacing", "newpage",
           "clearpage", "cleardoublepage", "noindent", "centering", "raggedright", "raggedleft", "bigskip",
           "medskip", "smallskip", "par", "linebreak", "pagebreak", "newline", "appendix", "frontmatter",
           "mainmatter", "backmatter", "today", "LaTeX", "TeX", "hline", "toprule", "midrule", "bottomrule",
           "studentname", "studentnumber", "supervisor", "course", "coursecode", "university", "department",
           "faculty", "degree", "subtitle", "titlepic", "logo", "acknowledgements", "acknowledgments", "dedication",
           "declaration", "keywords", "glossary", "newacronym", "newglossaryentry", "makeglossaries",
           "printglossaries", "printglossary", "printacronyms", "nomenclature", "printnomenclature", "lstinputlisting",
           "inputminted", "verb", "href_url", "tikz", "pgfplotsset", "usetikzlibrary", "captionsetup", "pdfbookmark",
           "phantomsection", "bibitem", "newtheorem", "theoremstyle", "DeclareMathOperator", "setstretch",
           "includepdf", "rule", "vfill", "hfill", "null", "and", "\\", "hyphenation", "titleformat", "titlespacing",
           "marginpar", "todo", "fixme", "affil", "orcid", "IEEEauthorblockN", "IEEEauthorblockA", "name",
           "candidatenumber", "candidate", "session", "school", "examiner", "wordcount", "word"}


def find_close(s, i, open_="{", close="}"):
    depth = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def strip_comments(s):
    out = []
    for line in s.split("\n"):
        m = re.search(r"(?<!\\)%", line)
        if m:
            line = line[:m.start()]
            if not line.strip():
                out.append("\x00COMMENT")  # a comment-only line does not end a paragraph
                continue
        out.append(line)
    s = "\n".join(out)
    s = re.sub(r"\n?\x00COMMENT\n?", "\n", s)  # collapse comment-only lines into their neighbours
    return s


def latex_resolve(path, files, getter, depth=0, seen=None):
    """Text of a LaTeX file with \\input/\\include files (same repository) inlined."""
    seen = seen if seen is not None else set()
    if path in seen or depth > 6:
        return "", seen
    seen.add(path)
    raw = getter(path)
    if raw is None:
        return "", seen
    s = strip_comments(dec(raw))
    base = os.path.dirname(path)

    def repl(m):
        name = m.group(1).strip()
        for cand in (name, name + ".tex"):
            for p in (os.path.normpath(os.path.join(base, cand)), os.path.normpath(cand)):
                if p in files:
                    t, _ = latex_resolve(p, files, getter, depth + 1, seen)
                    return "\n\n" + t + "\n\n"
        return "\n\n"
    s = INCLUDE.sub(repl, s)
    return s, seen


def remove_env(s, name):
    pat = re.compile(r"\\begin\{(" + name + r")\}")
    while True:
        m = pat.search(s)
        if not m:
            return s
        env = m.group(1)
        endm = re.search(r"\\end\{" + re.escape(env) + r"\}", s[m.end():])
        if not endm:
            return s[:m.start()]
        s = s[:m.start()] + "\n\n" + s[m.end() + endm.end():]


def math_inline(content):
    c = content.strip()
    if not c:
        return ""
    if re.fullmatch(r"\\([A-Za-z]+)", c) and c[1:] in GREEK:
        return GREEK[c[1:]]
    if "\\" not in c and len(c) <= 24:
        return re.sub(r"[{}^_]", "", c)
    c2 = re.sub(r"\\(" + "|".join(GREEK) + r")\b", lambda m: GREEK[m.group(1)], c)
    c2 = re.sub(r"\\(mathrm|text|mathit|mathbf|textrm)\{([^{}]*)\}", r"\2", c2)
    c2 = c2.replace("\\%", "%").replace("\\times", "×").replace("\\cdot", "·").replace("\\pm", "±")
    c2 = c2.replace("\\approx", "≈").replace("\\leq", "≤").replace("\\geq", "≥").replace("\\,", " ")
    if "\\" not in c2 and len(c2) <= 30:
        return re.sub(r"[{}^_]", "", c2)
    return ""


def latex_cmds(s, depth=0):
    """Replace LaTeX commands: keep the text argument of formatting commands, drop the rest."""
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        m = re.match(r"\\([A-Za-z]+\*?|.)", s[i:], re.S)
        name = m.group(1)
        j = i + m.end()
        if len(name) == 1 and not name.isalpha():
            out.append({"%": "%", "&": "&", "$": "$", "#": "#", "_": "_", "{": "{", "}": "}", ",": " ",
                        " ": " ", "\\": " ", "-": "", "/": "", "@": "", "'": "", "`": "", '"': "", "^": "",
                        "~": "", ";": " ", "!": "", ":": " ", ".": "", "\n": " "}.get(name, ""))
            i = j
            continue
        k0 = j
        while k0 < len(s) and s[k0] in " \t":
            k0 += 1
        j2 = k0
        while j2 < len(s) and s[j2] == "[":
            k = find_close(s, j2, "[", "]")
            if k < 0 or k - j2 > 300:
                break
            j2 = k + 1
        base = name.rstrip("*")
        multi = base in ("textcolor", "colorbox", "foreignlanguage", "SI", "hyperlink", "mintinline", "href")
        args = []
        while j2 < len(s) and s[j2] == "{":
            k = find_close(s, j2)
            if k < 0:
                break
            args.append(s[j2 + 1:k])
            j2 = k + 1
            if not (multi or base in DROPARG or name in DROPARG) or len(args) >= 3 or (multi and len(args) >= 2):
                break
        if args or j2 > k0:
            j = j2
        if base in GREEK:
            out.append(GREEK[base])
        elif base in DROPARG or name in DROPARG:
            pass
        elif multi and len(args) >= 2:
            out.append(latex_cmds(args[-1], depth + 1) if depth < 8 else "")
        elif base == "SI" and args:
            out.append(args[0])
        elif base in ("chapter", "section", "subsection", "subsubsection", "paragraph", "subparagraph") and args:
            out.append("\n\n" + (latex_cmds(args[0], depth + 1) if depth < 8 else "") + "\n\n")
        elif args and base in KEEPARG:
            out.append(latex_cmds(args[0], depth + 1) if depth < 8 else "")
        elif base in ("ldots", "dots", "textellipsis"):
            out.append("...")
        elif base == "textendash":
            out.append("\u2013")
        elif base == "textemdash":
            out.append("\u2014")
        elif base in ("textquoteright", "rq"):
            out.append("\u2019")
        elif base == "LaTeX":
            out.append("LaTeX")
        elif args and len(args) == 1 and not base.startswith(("new", "renew", "set", "def")):
            # unknown command with one argument: most are formatting; keep the text if it looks like words
            a = args[0]
            if re.search(r"[A-Za-z]{3,} [A-Za-z]{2,}", a) and depth < 8:
                out.append(latex_cmds(a, depth + 1))
        i = j
    return "".join(out)


def latex_to_paras(s):
    m = re.search(r"\\begin\{document\}", s)
    if m:
        s = s[m.end():]
    m = re.search(r"\\end\{document\}", s)
    if m:
        s = s[:m.start()]
    # back matter
    for pat in (r"\\appendix\b", r"\\begin\{appendices\}", r"\\bibliography\{", r"\\printbibliography",
                r"\\begin\{thebibliography\}", r"\\backmatter\b"):
        m = re.search(pat, s)
        if m:
            s = s[:m.start()]
    s = re.sub(r"\\verb(.)(.*?)\1", " ", s)
    for env in DROP_ENVS:
        if "__never" in env:
            continue
        s = remove_env(s, env)
    s = re.sub(r"\$\$.*?\$\$", "\n", s, flags=re.S)
    s = re.sub(r"\\\[.*?\\\]", "\n", s, flags=re.S)
    s = re.sub(r"\\\((.*?)\\\)", lambda m: math_inline(m.group(1)), s, flags=re.S)
    s = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", lambda m: math_inline(m.group(1)), s, flags=re.S)
    # \href{url}{text}
    s = re.sub(r"\\href\{[^}]*\}", "", s)
    # headings become their own paragraphs
    s = re.sub(r"\\(chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?\s*(\[[^\]]*\])?\s*\{",
               r"\n\n\\\1{", s)
    s = re.sub(r"\\item\s*(\[[^\]]*\])?", "\n\n", s)
    s = re.sub(r"\\begin\{(itemize|enumerate|description|quote|quotation|abstract|verse|spacing|"
               r"singlespace|onehalfspace|doublespace)\}(\{[^}]*\})?", "\n\n", s)
    s = re.sub(r"\\end\{[^}]*\}", "\n\n", s)
    s = re.sub(r"\\begin\{[^}]*\}(\[[^\]]*\])?(\{[^}]*\})*", "\n\n", s)
    s = latex_cmds(s)
    s = s.replace("~", " ").replace("``", "“").replace("''", "”").replace("---", "—").replace("--", "–")
    s = re.sub(r"[{}]", "", s)
    paras = []
    for blk in re.split(r"\n\s*\n", s):
        p = tidy(" ".join(blk.split()))
        if p:
            paras.append(p)
    return paras


# ------------------------------------------------------------------------------------------------ markdown and text

def md_to_paras(s, rmd=False):
    s = s.replace("\r\n", "\n")
    s = re.sub(r"\A---\n.*?\n---\n", "", s, flags=re.S)  # YAML front matter
    s = re.sub(r"```.*?```", "\n", s, flags=re.S)
    s = re.sub(r"~~~.*?~~~", "\n", s, flags=re.S)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"\$\$.*?\$\$", "\n", s, flags=re.S)
    s = re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", lambda m: math_inline(m.group(1)), s)
    lines = []
    for line in s.split("\n"):
        if line.lstrip().startswith("|") or re.match(r"^\s*[-=*_]{3,}\s*$", line) or line.startswith("    "):
            lines.append("")
            continue
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"\[([^\]]*)\]\[[^\]]*\]", r"\1", line)
        line = re.sub(r"<[^>]+>", "", line)
        line = re.sub(r"`([^`]*)`", r"\1", line)
        line = re.sub(r"^\s*#+\s*", "\n", line)
        line = re.sub(r"^\s*([-*+]|\d+[.)])\s+", "\n", line)
        line = re.sub(r"^\s*>\s?", "", line)
        line = re.sub(r"(\*\*|__)(.+?)\1", r"\2", line)
        line = re.sub(r"(?<![\w*])([*_])(?!\s)(.+?)(?<!\s)\1(?![\w*])", r"\2", line)
        line = re.sub(r"\[\^?\d+\]", "", line)
        lines.append(line)
    s = "\n".join(lines)
    return [tidy(" ".join(b.split())) for b in re.split(r"\n\s*\n", s) if b.strip()]


def txt_to_paras(s):
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", s)
    if len(blocks) <= 2 and s.count("\n") > 20:
        # one line per paragraph
        blocks = s.split("\n")
    return [tidy(" ".join(b.split())) for b in blocks if b.strip()]


# ---------------------------------------------------------------------------------------------------------- docx

def docx_to_paras(raw):
    import docx
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        total = sum(i.file_size for i in z.infolist())
        if total > 200_000_000:
            raise ValueError("docx too large when unpacked")
    d = docx.Document(io.BytesIO(raw))
    cp = d.core_properties
    names = [x for x in (cp.author, cp.last_modified_by) if x]
    paras = []
    for p in d.paragraphs:
        t = unicodedata.normalize("NFKC", p.text).strip()
        if not t:
            continue
        style = (p.style.name if p.style is not None else "") or ""
        if re.match(r"(?i)(caption|toc|table of figures|title|subtitle|header|footer|bibliography)", style):
            continue
        paras.append(tidy(" ".join(t.split())))
    return paras, names


# ----------------------------------------------------------------------------------------------------------- pdf

def pdf_worker():
    """Run in a separate process: PDF bytes on stdin, JSON list of page texts on stdout."""
    import logging
    logging.disable(logging.CRITICAL)
    import pypdf
    raw = sys.stdin.buffer.read()
    try:
        r = pypdf.PdfReader(io.BytesIO(raw))
        if r.is_encrypted:
            r.decrypt("")
        n = len(r.pages)
        if n > 150:
            print(json.dumps({"err": f"{n} pages"}))
            return
        pages = []
        for pg in r.pages:
            try:
                pages.append(pg.extract_text() or "")
            except Exception:
                pages.append("")
        meta = {}
        try:
            md = r.metadata or {}
            meta = {k: str(md.get(k) or "") for k in ("/Author", "/Title", "/Creator", "/Producer")}
        except Exception:
            pass
        print(json.dumps({"pages": pages, "meta": meta}))
    except Exception as e:
        print(json.dumps({"err": type(e).__name__}))


def pdf_pages(raw, timeout=120):
    try:
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--pdf-worker"], input=raw,
                           capture_output=True, timeout=timeout, cwd="/")
    except subprocess.TimeoutExpired:
        raise ValueError("pdf: timeout")
    try:
        d = json.loads(r.stdout.decode("utf-8", "replace") or "{}")
    except json.JSONDecodeError:
        raise ValueError("pdf: bad worker output")
    if "pages" not in d:
        raise ValueError("pdf: " + str(d.get("err", "failed")))
    return d["pages"], d.get("meta", {})


CITE = re.compile(r"(\b(19|20)\d\d\b|https?:|www\.|\bpp?\.|\bvol\.|retrieved|accessed|\bet al|[“\x22].+[”\x22]|\bibid\b|"
                  r"\bop\. cit)", re.I)


FOOT = re.compile(r"^\d{1,3}\s?([A-Z][\w'’.-]+,\s|[“\x22]|https?:|www\.|Ibid|See\s|[A-Z][\w'’-]+\s[A-Z]\.,)")


def is_foot(st):
    if re.match(r"^\d{1,3}\s?[.)]", st) or len(st.split()) < 2:
        return False
    if FOOT.match(st):
        return True
    return bool(re.match(r"^\d{1,3}\s?[A-Z]", st)) and bool(CITE.search(st)) and len(st.split()) >= 4


def drop_footnotes(ls):
    """Cut a page's footnote block: from the first footnote-like line in the lower half of the page to its end."""
    n = len(ls)
    out = []
    for i, l in enumerate(ls):
        st = l.strip()
        if is_foot(st):
            if i >= 0.45 * n:
                return out
            continue
        out.append(l)
    return out


def pdf_to_paras(pages):
    pages = [unicodedata.normalize("NFKC", pg) for pg in pages]
    lines_by_page = [drop_footnotes([l.rstrip() for l in pg.split("\n")]) for pg in pages]
    # repeated headers/footers
    cnt = collections.Counter()
    for ls in lines_by_page:
        seen = set()
        for l in ls[:3] + ls[-3:]:
            k = re.sub(r"\d+", "#", l.strip().lower())
            if k and k not in seen:
                cnt[k] += 1
                seen.add(k)
    rep = {k for k, v in cnt.items() if v >= max(3, 0.3 * len(pages))}
    lines = []
    for ls in lines_by_page:
        for l in ls:
            st = l.strip()
            if not st or re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", st, re.I):
                continue
            if re.sub(r"\d+", "#", st.lower()) in rep:
                continue
            lines.append(st)
        lines.append("\x00PAGE")
    lens = sorted(len(l) for l in lines if l != "\x00PAGE" and len(l) > 20)
    med = lens[len(lens) // 2] if lens else 80
    paras, cur = [], []
    for idx, l in enumerate(lines):
        if l == "\x00PAGE":
            continue
        if cur and cur[-1].endswith("-") and l[:1].islower():
            cur[-1] = cur[-1][:-1] + l
        else:
            cur.append(l)
        short = len(l) < 0.75 * med
        ends = bool(re.search(r"[.!?:][\"'”’)]?$", l))
        heading = len(l) < 0.6 * med and not ends and len(l.split()) <= 12
        if (short and ends) or heading:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return [tidy(p) for p in paras if p.strip()]


# --------------------------------------------------------------------------------------------- candidates per repo

def name_score(path):
    p = path.lower()
    b = os.path.basename(p)
    s = 0
    for kw, w in (("main", 3), ("report", 4), ("thesis", 4), ("dissertation", 4), ("essay", 5), ("paper", 3),
                  ("final", 3), ("nea", 4), ("ia", 2), ("ee", 1), ("extended", 4), ("exploration", 4),
                  ("writeup", 4), ("write-up", 4), ("write_up", 4), ("lab", 3), ("project", 2), ("coursework", 4),
                  ("assignment", 2), ("document", 2), ("tok", 3), ("draft", -1), ("readme", -3), ("notes", -3),
                  ("old", -2), ("backup", -2), ("copy", -2), ("test", -2), ("abstract", -2), ("proposal", -1),
                  ("plan", -1), ("outline", -2)):
        if re.search(r"(^|[^a-z])" + re.escape(kw) + r"([^a-z]|$)", b):
            s += w
    return s


def candidates_from_tree(files):
    """Pick document files from a tree (sizes are checked after fetching); returns (others, tex files)."""
    sel, tex = [], {}
    for f in files:
        p = f["path"]
        ext = os.path.splitext(p)[1].lower()
        if ext not in EXTS:
            continue
        if SKIPDIR.search(os.path.dirname(p)) or SKIPNAME.match(os.path.basename(p)) or SKIPPATH.search(p):
            continue
        if ext in (".tex", ".ltx"):
            tex[p] = f
            continue
        sel.append(f)
    return sel, tex


def size_ok(path, n):
    lo, hi = LIMITS.get(os.path.splitext(path)[1].lower(), TEXT_LIMITS)
    return lo <= n <= hi


def process_repo(base, rid, sset):
    d = os.path.join(base, rid)
    res = {"repo_id": rid, "cands": [], "error": None}
    try:
        head = git(d, "rev-parse", "HEAD").decode().strip()
    except Exception as e:
        res["error"] = "no HEAD"
        return res
    pre = git(d, "rev-list", "-1", "--before=" + CUTOFF, "HEAD").decode().strip() or None
    res["head"], res["pre"] = head, pre
    try:
        res["authors"] = author_names(d)
    except Exception:
        res["authors"] = []
    modes = []
    if pre:
        modes.append(("pre", pre))
    if sset == "ib" and head != pre:
        modes.append(("post", head))
    seen_oids = set()
    for mode, ref in modes:
        files = ls_tree(d, ref)
        if len(files) > 20000:
            res["error"] = "huge tree"
            break
        sel, tex = candidates_from_tree(files)
        # LaTeX: read all .tex (bounded), find roots
        if len(tex) > 120:
            texlist = sorted(tex.values(), key=lambda f: (f["path"].count("/"), -name_score(f["path"])))[:120]
        else:
            texlist = list(tex.values())
        ranked = sorted(sel, key=lambda f: (-name_score(f["path"]), f["path"].count("/"), f["path"]))
        others, nbin = [], 0
        for f in ranked:
            binary = os.path.splitext(f["path"])[1].lower() in (".pdf", ".docx")
            if binary and nbin >= 5:
                continue
            others.append(f)
            nbin += binary
            if len(others) >= 14:
                break
        want = [f["oid"] for f in texlist + others]
        fetch_blobs(d, want)
        blobs = read_blobs(d, want)
        texfiles = {f["path"]: f for f in texlist}
        roots = []
        for f in texlist:
            b = blobs.get(f["oid"])
            if b and re.search(rb"\\documentclass|\\begin\{document\}", b):
                roots.append(f)
        for f in roots:
            def getter(p):
                return blobs.get(texfiles[p]["oid"]) if p in texfiles else None
            try:
                s, used = latex_resolve(f["path"], set(texfiles), getter)
                names = []
                for m in re.finditer(r"\\(author|name|studentname|candidate|candidatenumber|studentnumber|email|"
                                     r"supervisor|school|university|institute|affiliation)\s*(\[[^\]]*\])?\s*\{", s):
                    k = find_close(s, m.end() - 1)
                    if k > 0:
                        names.append(m.group(1) + ":" + " ".join(s[m.end():k].split())[:300])
                paras = latex_to_paras(s)
            except Exception as e:
                continue
            used = sorted(used)
            key = tuple(texfiles[p]["oid"] for p in used)
            if mode == "post" and key in seen_oids:
                continue
            seen_oids.add(key)
            res["cands"].append({"mode": mode, "ref": ref, "path": f["path"], "fmt": "tex", "files": used,
                                 "paras": paras, "names": names})
        tex_stems = {os.path.splitext(f["path"])[0].lower() for f in roots}
        for f in others:
            ext = os.path.splitext(f["path"])[1].lower()
            if mode == "post" and f["oid"] in seen_oids:
                continue
            seen_oids.add(f["oid"])
            b = blobs.get(f["oid"])
            if b is None or b.startswith(b"version https://git-lfs") or not size_ok(f["path"], len(b)):
                continue
            if ext == ".pdf" and os.path.splitext(f["path"])[0].lower() in tex_stems:
                continue  # compiled output of a LaTeX root we already have
            try:
                names = []
                if ext == ".pdf":
                    pages, meta = pdf_pages(b)
                    paras = pdf_to_paras(pages)
                    names = [meta.get("/Author", "")] if meta.get("/Author") else []
                    fmt = "pdf"
                elif ext == ".docx":
                    paras, names = docx_to_paras(b)
                    fmt = "docx"
                elif ext in (".md", ".markdown", ".rmd"):
                    paras = md_to_paras(dec(b), rmd=ext == ".rmd")
                    fmt = "md"
                else:
                    paras = txt_to_paras(dec(b))
                    fmt = "txt"
            except Exception as e:
                res.setdefault("extract_errors", []).append(f"{ext}: {str(e)[:60]}")
                continue
            if fmt in ("md", "txt"):
                m = re.search(r"(?im)^\s*(author|name|by)\s*:\s*(.+)$", dec(b)[:3000])
                if m:
                    names.append(m.group(2).strip()[:100])
            res["cands"].append({"mode": mode, "ref": ref, "path": f["path"], "fmt": fmt, "files": [f["path"]],
                                 "paras": paras, "names": names, "head_raw": [p[:200] for p in paras[:25]]})
    # evidence and stats
    keep = []
    for c in res["cands"]:
        c["paras_raw_n"] = len(c["paras"])
        c["paras"] = trim_tail(cut_backmatter(c["paras"]))
        st = stats(c["paras"])
        c.update(st)
        if st["prose_words"] < 250 or st["stop_ratio"] < 0.18:
            continue
        lc = last_commit(d, c["ref"], c["files"])
        if not lc:
            continue
        c["commit"], c["author_date"], c["committer_date"] = lc
        if c["mode"] == "post":
            fc = first_commit(d, c["ref"], c["path"])
            c["first_commit_date"] = fc[2] if fc else None
            if c["committer_date"] < "2022-11-30" and c["author_date"] < "2022-11-30":
                continue  # unchanged since before the cutoff: covered by the pre pass
        keep.append(c)
    res["cands"] = keep
    return res


def main():
    if sys.argv[1:] == ["--pdf-worker"]:
        pdf_worker()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["student_academic", "ib"])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--repos", help="comma-separated repo ids (default: all cloned, not yet extracted)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--delete-after", action="store_true",
                    help="delete each clone once its candidates are written (disk limit); _cand keeps the evidence")
    ap.add_argument("--cleanup-only", action="store_true",
                    help="only delete clones that already have a _cand file, and stale .tmp clone directories")
    a = ap.parse_args()
    base = os.path.join(ROOT, "data", "raw", a.set)
    out = os.path.join(base, "_cand")
    os.makedirs(out, exist_ok=True)
    if a.cleanup_only:
        n = 0
        for x in sorted(os.listdir(base)):
            d = os.path.join(base, x)
            done = re.fullmatch(r"repo_\d{4,5}", x) and os.path.exists(os.path.join(out, x + ".json"))
            stale = re.fullmatch(r"repo_\d{4,5}\.tmp", x)
            if os.path.isdir(d) and (done or stale):
                shutil.rmtree(d)
                n += 1
        print(f"deleted {n} clone directories")
        return
    if a.repos:
        rids = a.repos.split(",")
    else:
        rids = sorted(x for x in os.listdir(base) if re.fullmatch(r"repo_\d{4,5}", x))
    if not a.redo:
        rids = [r for r in rids if not os.path.exists(os.path.join(out, r + ".json"))]
    print(f"extracting {len(rids)} repositories", flush=True)
    t0 = time.time()

    def one(rid):
        try:
            res = process_repo(base, rid, a.set)
        except Exception as e:
            res = {"repo_id": rid, "cands": [], "error": f"{type(e).__name__}: {str(e)[:200]}"}
        tmp = os.path.join(out, rid + ".json.part")
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, os.path.join(out, rid + ".json"))
        if a.delete_after:
            shutil.rmtree(os.path.join(base, rid), ignore_errors=True)
        return rid, len(res["cands"]), res.get("error")

    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for i, (rid, n, err) in enumerate(ex.map(one, rids), 1):
            if err or i % 50 == 0:
                print(f"{i}/{len(rids)} {rid} cands={n} err={err} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

"""HC3 Plus (Su et al., "HC3 Plus: A Semantic-Invariant Human ChatGPT Comparison Corpus"; repo
chatgpt-comparison-detection-HC3-Plus). data/<lang>/*.jsonl rows are {"text", "label"}: 0 = human, 1 = ChatGPT
(run_s2s.py maps "0" -> human, "1" -> model). Only the English part is read; data/zh (Chinese) is skipped.

English files:
  test_hc3_QA.jsonl, val_hc3_QA.jsonl  HC3 question answering: human answers (Reddit ELI5, open_qa, wiki_csai,
      medicine, finance) vs ChatGPT answers. Rows are ordered by question (human answers, then ChatGPT answers), so
      group = "<file>:<n>" per run "0*1+".
  test_hc3_si.jsonl  HC3-SI ("semantic-invariant") test set: 19071 (ChatGPT, human) pairs in task blocks:
      rows [0, 6000) paraphrase of HC3 questions (human = the original question, AI = ChatGPT's paraphrase),
      [6000, 12000) CNN/DailyMail summarisation (human = reference highlights, AI = ChatGPT summary of the article),
      [12000, 32148) translation into English (WMT / news2016; human = reference translation, AI = ChatGPT's),
      [32148, 38142) XSum summarisation (human = reference summary, AI = ChatGPT summary). group = "test_si:<pair>".
  train.jsonl (HC3-SI train + HC3 QA train) and val_hc3_si.jsonl are shuffled and carry no task field: the task of
      each row is predicted by a logistic-regression classifier (word 1-2-grams, char 2-4-grams, length/punctuation
      features) trained on the rows whose task is known (test_hc3_si blocks + the QA files), one model for human and
      one for ChatGPT rows; meta task_source="classifier", task_prob. Two-fold cross-validation on the known rows:
      96-98% task accuracy for ChatGPT rows and ~1.3% errors on the rewrite-vs-not decision below; ~95% for human
      rows (where the task only sets the domain). No pairing is recoverable there: group None.

Label mapping (ChatGPT outputs always derive from a human input text here):
  paraphrase -> -1 "paraphrased" and translation -> -1 "translated": both re-express one specific human text
      (sentence for sentence, same content), i.e. human text rewritten by AI. ChatGPT paraphrase outputs that are
      refusals / requests for the text ("Can you provide more context?") contain nothing of the human text -> 1.
  summarisation -> 1 "summarized" (a new, condensed text written by ChatGPT from a human article);
  QA answers -> 1 "plain". Human rows -> 0 whatever the task. meta["task"] keeps the task so this can be remapped.
Domain: paraphrase/QA -> "qa" (questions/answers), summarisation/translation -> "news".
"""
import os
import re

from ._util import doc, read_jsonl

SOURCE = "chatgpt-comparison-detection-HC3-Plus"

TEST_SI_BLOCKS = [(0, 6000, "paraphrase", "hc3_questions"), (6000, 12000, "summarization", "cnn_dailymail"),
                  (12000, 32148, "translation", "wmt_news2016"), (32148, 38142, "summarization", "xsum")]
DOMAIN = {"paraphrase": "qa", "qa": "qa", "summarization": "news", "translation": "news"}
REFUSAL = re.compile(r"provide (more|some|additional) (context|information|details)|(share|provide) the (text|sentence|"
                     r"question|passage|statement)|need(s)? to be (paraphrased|rephrased|reworded)|I'm sorry|I am sorry"
                     r"|as an AI|language model", re.I)


def _rows(path, name):
    return list(read_jsonl(os.path.join(path, "data", "en", name)))


def _qa_groups(rows, stem):
    seg, prev, out = 0, None, []
    for r in rows:
        if r["label"] == 0 and prev == 1:
            seg += 1
        prev = r["label"]
        out.append(f"{stem}:{seg}")
    return out


def _test_si_tasks(rows):
    if len(rows) != TEST_SI_BLOCKS[-1][1]:
        raise ValueError(f"test_hc3_si.jsonl has {len(rows)} rows, expected {TEST_SI_BLOCKS[-1][1]}")
    out = []
    for lo, hi, task, sub in TEST_SI_BLOCKS:
        out += [(task, sub)] * (hi - lo)
    # sanity: pairs alternate AI/human and the CNN/DM block is the one with " .\n"-separated highlights
    assert all(rows[i]["label"] == 1 and rows[i + 1]["label"] == 0 for i in range(0, len(rows), 2))
    hl = [bool(re.search(r" \.\n", r["text"])) for r in rows]
    assert sum(hl[6000:12000]) > 2900 and sum(hl[:6000]) + sum(hl[12000:]) < 30
    return out


def _struct(t):
    w = len(t.split())
    toks = [f"LEN{min(12, int(2 * (w + 1).bit_length()))}"]
    for name, cond in (("HASQ", "?" in t), ("ENDNL", t.endswith("\n")), ("HASNL", "\n" in t),
                       ("HLNL", re.search(r" \.\n", t)), ("SPTOK", re.search(r" (,|\.|'s|n't|\?) ", t)),
                       ("STARTQ", t.startswith('"'))):
        if cond:
            toks.append(name)
    return " ".join(toks)


class _TaskModel:
    def __init__(self, texts, tasks):
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self._hstack = hstack
        self.vecs = [
            (TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[?\"']"),
             lambda T: T),
            (TfidfVectorizer(lowercase=False, token_pattern=r"\S+"), lambda T: [_struct(t) for t in T]),
            (TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True, lowercase=False),
             lambda T: T),
        ]
        X = hstack([v.fit_transform(f(texts)) for v, f in self.vecs]).tocsr()
        self.model = LogisticRegression(C=10, max_iter=3000, solver="lbfgs")
        self.model.fit(X, tasks)

    def predict(self, texts):
        X = self._hstack([v.transform(f(texts)) for v, f in self.vecs]).tocsr()
        P = self.model.predict_proba(X)
        cls = self.model.classes_
        return [(str(cls[p.argmax()]), round(float(p.max()), 3)) for p in P]


def _ai_doc(doc_id, text, task, subset, group, **meta):
    if task == "paraphrase" and not REFUSAL.search(text):
        label, variant = -1, "paraphrased"
    elif task == "translation":
        label, variant = -1, "translated"
    elif task == "summarization":
        label, variant = 1, "summarized"
    else:
        label, variant = 1, "plain"
        if task == "paraphrase":
            meta["refusal"] = True
    return doc(doc_id, text, label, "chatgpt", DOMAIN[task], subset=subset, group=group, variant=variant, task=task,
               **meta)


def load(path):
    files = {n: _rows(path, n) for n in sorted(os.listdir(os.path.join(path, "data", "en"))) if n.endswith(".jsonl")}
    expected = {"test_hc3_QA.jsonl", "test_hc3_si.jsonl", "train.jsonl", "val_hc3_QA.jsonl", "val_hc3_si.jsonl"}
    if set(files) != expected:
        raise ValueError(f"unexpected HC3-Plus files: {sorted(files)}")
    si_tasks = _test_si_tasks(files["test_hc3_si.jsonl"])

    # known-task rows train the task classifiers for the shuffled files
    known = [(r["text"], r["label"], t) for r, (t, _) in zip(files["test_hc3_si.jsonl"], si_tasks)]
    known += [(r["text"], r["label"], "qa") for n in ("test_hc3_QA.jsonl", "val_hc3_QA.jsonl") for r in files[n]]
    models = {lab: _TaskModel([t for t, l, _ in known if l == lab], [k for _, l, k in known if l == lab])
              for lab in (0, 1)}
    predicted = {}
    for n in ("train.jsonl", "val_hc3_si.jsonl"):
        rows = files[n]
        pred = [None] * len(rows)
        for lab in (0, 1):
            idx = [i for i, r in enumerate(rows) if r["label"] == lab]
            for i, p in zip(idx, models[lab].predict([rows[i]["text"] for i in idx])):
                pred[i] = p
        predicted[n] = pred

    for n, rows in files.items():
        stem = n[: -len(".jsonl")]
        split = stem.split("_")[0]
        if n in predicted:
            info = [dict(task=t, task_source="classifier", task_prob=p) for t, p in predicted[n]]
            groups = [None] * len(rows)
        elif n == "test_hc3_si.jsonl":
            info = [dict(task=t, task_source="file_order", source_dataset=s) for t, s in si_tasks]
            groups = [f"test_si:{i // 2}" for i in range(len(rows))]
        else:
            info = [dict(task="qa", task_source="file")] * len(rows)
            groups = _qa_groups(rows, stem)
        for i, (r, m, g) in enumerate(zip(rows, info, groups)):
            text = r["text"]
            if not text.strip():
                continue
            m = dict(m, split=split)
            if r["label"] == 0:
                yield doc(f"en/{n}:{i}", text, 0, "human", DOMAIN[m["task"]], subset=stem, group=g, **m)
            elif r["label"] == 1:
                yield _ai_doc(f"en/{n}:{i}", text, m.pop("task"), stem, g, **m)
            else:
                raise ValueError(f"en/{n}:{i}: label {r['label']!r}")

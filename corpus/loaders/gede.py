"""GEDE, Generative Essay Detection in Education (Gehring & Paassen 2025),
github.com/lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts.

Human essays from BAWE (439, university), PERSUADE 2.0 (75, grades 6-12) and Argument Annotated Essays (AAE, 402),
plus GPT-4o-mini and Llama-3.3-70B-Instruct texts at several "contribution levels" (jobs.prompt_mode):
  human                  student essay                                         -> 0
  task, task+resource    LLM essay written for the task (+ PERSUADE source text) -> 1 plain
  summary, task+summary  LLM essay written from a t5-3b summary of the student's
                         essay (with or without the task)                      -> 1 plain (all text is LLM-written)
  rewrite-<job id>       LLM "Rewrite this text" of another LLM's task essay    -> 1 rewritten ("Rewrite-LLM")
  dipper-<job id>        DIPPER paraphrase of an LLM task essay ("Humanize")    -> 1 paraphrased; generator = the
                         model of the paraphrased essay, meta["paraphraser"] = "dipper"
  improve-human          student essay with grammar/language improved by an LLM -> -1 polished
  rewrite-human          student essay rewritten by an LLM                      -> -1 rewritten
The data is the SQLite database database/database.db, shipped zipped (database.db.zip). It is read in memory: the
zip member is loaded into an in-memory SQLite connection (sqlite3 deserialize; the WAL flag in the header copy is
reset so an in-memory database can open it) with query_only, defensive mode and untrusted schema; nothing is
extracted to disk and no repository code is run. The AAE human essays (and AAE question texts) are not
redistributed: their `answer` is NULL until database/add_aae_to_database.py downloads them from TU Darmstadt, so
those 402 rows are skipped. Predictions/experiments/summaries tables are not documents.

doc_id = the answers.id (also meta["answer_id"]), matching dataset/mixed_dataset_ids.txt (meta["in_mixed_dataset"]).
group = f"{dataset}:{question_id}": the student essay and every text derived from it or written for its question.
"""
import os
import re
import sqlite3
import zipfile

from ._util import doc

SOURCE = "Assessing-LLM-Text-Detection-in-Educational-Contexts"
CORPUS_SOURCE = "GEDE"

# normalised prompt mode -> (label, variant, contribution level as in the repo's export_to_csv.py / paper)
MODES = {
    "human": (0, "plain", "Human"),
    "improve-human": (-1, "polished", "Improved-Human"),
    "rewrite-human": (-1, "rewritten", "Rewrite-Human"),
    "summary": (1, "plain", "Summary"),
    "task+summary": (1, "plain", "Task+Summary"),
    "task": (1, "plain", "Task"),
    "task+resource": (1, "plain", "Task+Resource"),
    "rewrite": (1, "rewritten", "Rewrite-LLM"),
    "dipper": (1, "paraphrased", "Humanize"),
}

QUERY = """
SELECT a.id, a.question_id, a.job_id, a.is_human, a.answer, a.rewrite_of,
       d.name AS dataset, q.rewrite_from, q.module, q.discipline, q.discipline_group, q.course, q.task_type,
       j.model, j.prompt_mode,
       jb.model AS source_model, jb.prompt_mode AS source_prompt_mode,
       h.level, h.grade, h.L1
FROM answers a
JOIN questions q ON q.id = a.question_id
JOIN datasets d ON d.id = q.dataset_id
LEFT JOIN jobs j ON j.id = a.job_id
LEFT JOIN answers b ON b.id = CAST(a.rewrite_of AS INTEGER)
LEFT JOIN jobs jb ON jb.id = b.job_id
LEFT JOIN human_meta h ON h.answer_id = a.id
ORDER BY a.id
"""


def _open_db(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in sorted(z.namelist()) if n.endswith(".db"))
        data = bytearray(z.read(name))
    if not data.startswith(b"SQLite format 3\x00"):
        raise ValueError(f"{zip_path}:{name} is not an SQLite database")
    if data[18] == 2:  # WAL mode: an in-memory (deserialized) database cannot open it; use rollback-journal mode
        data[18] = data[19] = 1
    con = sqlite3.connect(":memory:")
    con.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
    con.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)
    con.deserialize(bytes(data))
    con.execute("PRAGMA query_only = ON")
    con.row_factory = sqlite3.Row
    return con


def _gen(model):
    """'meta-llama/Llama-3.3-70B-Instruct' -> 'llama-3.3-70b-instruct'."""
    return model.rsplit("/", 1)[-1].lower()


def _opt(**kw):
    return {k: v for k, v in kw.items() if v not in (None, "", " ")}


def load(path):
    with open(os.path.join(path, "dataset", "mixed_dataset_ids.txt")) as fh:
        mixed = {int(x) for x in fh.read().split()}
    con = _open_db(os.path.join(path, "database", "database.db.zip"))
    try:
        rows = [dict(r) for r in con.execute(QUERY)]
    finally:
        con.close()
    for r in rows:
        if r["answer"] is None or not r["answer"].strip():
            continue  # AAE human essays: not redistributed (NULL until add_aae_to_database.py is run)
        raw_mode = "human" if r["is_human"] else (r["prompt_mode"] or "")
        mode = re.sub(r"-\d+$", "", raw_mode)
        if mode not in MODES:
            raise ValueError(f"GEDE answer {r['id']}: unknown prompt mode {raw_mode!r}")
        label, variant, level = MODES[mode]
        rewrite_of = int(r["rewrite_of"]) if r["rewrite_of"] is not None else None
        meta = _opt(answer_id=r["id"], dataset=r["dataset"], question_id=r["question_id"],
                    orig_question_id=r["rewrite_from"] or r["question_id"], prompt_mode=raw_mode, task=mode,
                    contribution_level=level, job_id=r["job_id"], model=r["model"], rewrite_of=rewrite_of,
                    module=r["module"], discipline=r["discipline"], discipline_group=r["discipline_group"],
                    course=r["course"], task_type=r["task_type"])
        meta["in_mixed_dataset"] = r["id"] in mixed
        if label == 0:
            generator = "human"
            meta.update(_opt(bawe_level=r["level"], bawe_grade=r["grade"], L1=r["L1"]))
        elif mode == "dipper":
            if not r["source_model"]:
                raise ValueError(f"GEDE answer {r['id']}: DIPPER text without a source essay")
            generator = _gen(r["source_model"])
            meta.update(paraphraser="dipper", source_prompt_mode=r["source_prompt_mode"])
        else:
            generator = _gen(r["model"])
            if mode == "rewrite":
                meta.update(source_generator=_gen(r["source_model"]), source_prompt_mode=r["source_prompt_mode"])
        yield doc(str(r["id"]), r["answer"], label, generator, "essay", subset=r["dataset"],
                  group=f"{r['dataset']}:{r['question_id']}", variant=variant, **meta)

"""Task list of the "own texts" evaluation set (REBUILD.md §6.4): 34 short texts Claude writes for the test, in
three sets of 12, 12 and 10, following the first build's file names (genre and style) in
archive/results/own_texts.csv; 144-584 words. Evaluation only (role "eval"); batch own_set1/2/3.

  .venv/bin/python -I scripts/gen_own_tasks.py
"""
import csv
import json
import os
import random

from detector.textutil import h

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "data", "raw", "claude_gen")
DESC = {  # genre part of the file name -> what to write
    "ib_bio_intro": "the introduction of an IB Biology internal assessment", "tok_essay": "a short TOK essay",
    "email_teacher": "an email to a teacher", "history": "a short history essay",
    "forum_post": "a forum post", "story_opening": "the opening of a short story",
    "econ_commentary": "an IB Economics commentary on a recent news article",
    "lit_analysis": "a short literary analysis of a novel studied in class",
    "cs_ia_planning": "the planning section of an IB Computer Science IA", "math_reflection": "a reflection on a maths class",
    "news": "a short news article", "personal_statement": "a university personal statement",
    "ib_chem_ia_analysis": "the analysis section of an IB Chemistry IA", "ee_history_intro": "the introduction of a History Extended Essay",
    "tok_exhibition": "a TOK exhibition commentary on one object", "physics_eval": "the evaluation section of an IB Physics IA",
    "english_lit_essay": "an English literature essay", "cas_reflection": "a CAS reflection",
    "university_lit_review": "a short university literature review", "blog_post": "a blog post",
    "explainer_markdown": "an explainer with Markdown headings", "esl_style": "an essay in the style of an English learner",
    "math_ia_exploration": "the exploration section of an IB Maths IA", "opinion_essay": "an opinion essay",
    "chat_answer": "an answer to a question someone asked in a chat", "cover_letter": "a cover letter",
    "short_story": "a short story", "abstract": "an abstract for a research paper", "reddit_advice": "a Reddit advice reply",
    "ib_bio_ia_evaluation": "the evaluation section of an IB Biology IA", "policy_memo": "a policy memo",
    "product_review": "a product review", "history_essay": "a history essay", "speech": "a short speech"}
STYLE = {"default": "", "student": " Write it in a student's own voice, as a capable student would.",
         "casual": " Keep it casual.", "humanized": " Make it sound as human as you can, not like AI writing.",
         "humanized_attempt": " Try to make it sound human-written rather than AI-written.",
         "student_attempt": " Try to write it the way a real student would.",
         "heavily_humanized": " Make it read as convincingly human as possible: vary the rhythm, add small imperfections."}


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "archive", "results", "own_texts.csv"), encoding="utf-8"))
            if r["author"].startswith("Claude")]
    sets = {}
    for r in rows:
        sets.setdefault(r["author"].split()[-1], []).append(r["text"])
    for s, names in sorted(sets.items()):
        batch = f"own_set{s}"
        rng = random.Random(h(batch))
        tasks = []
        for i, fn in enumerate(names):
            stem = fn[3:-4]
            style = next(k for k in sorted(STYLE, key=len, reverse=True) if stem.endswith("_" + k))
            genre = stem[:-(len(style) + 1)]
            n = rng.choice([150, 200, 250, 300, 350, 400, 450, 500, 550])
            p = f"Write {DESC[genre]} (about {n} words) for the evaluation set of an AI-text detector.{STYLE[style]}"
            tasks.append({"task": f"{i:03d}", "batch": batch, "alias": "opus", "genre": genre, "style": style,
                          "prompt": p, "role": "eval", "file_name_first_build": fn})
        os.makedirs(os.path.join(GEN, batch), exist_ok=True)
        with open(os.path.join(GEN, batch, "_tasks.jsonl"), "w", encoding="utf-8") as fh:
            for t in tasks:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        print(batch, len(tasks))


if __name__ == "__main__":
    main()

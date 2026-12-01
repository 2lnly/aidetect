# 004: Text generated for the project (M3)

Written 2026-12-01, before any text was generated (REBUILD.md §6.4). The held-out batches below are also written to
`data/raw/claude_gen/SPLITS.json` before generation starts and never change afterwards.

## Writers

- Claude Code subagents started with the Agent tool's `model` alias: `opus`, `sonnet`, `haiku`, `fable`. On
  2026-12-01 these run claude-opus-5-5 (the parent session's own version), claude-sonnet-5-5, claude-haiku-5-5 and
  claude-fable-5-2. The first build had Fable 5.1; Fable 5.2 is what the alias runs now.
- Custom agent definitions with pinned model ids (REBUILD.md §6.4) are only loaded when a session starts, and a
  headless `claude -p` run with an explicit model id was refused by this session's permission classifier. So each
  writer reports the exact model id it runs as (from its own system prompt), and that id, not the alias, is stored in
  every document. A document whose writer reports another family than the alias asks for is discarded.
- Writers are told to answer each request exactly as they would answer a user in the Claude app (content, length,
  formatting, tone), without mentioning files, tools or the task. Each document is one response.

## Batches (document counts per model; four models)

| batch name | genre / purpose | per model | split |
|---|---|---|---|
| `g1_<m>` .. `g4_<m>` | general rounds: IB coursework (IA sections, EE excerpts, TOK essays, CAS reflections), university (essays, lab-report discussions, literature reviews, reflections), web (blog posts, news, product reviews, forum answers, explainers), general (emails, letters, cover letters, stories, speeches, memos, personal statements); styles default, student voice, humanized, casual, notes-to-prose | 4 × 55 | train |
| `g5_<m>_test` | the same mix, separate prompt list | 60 | **held out** |
| `opus_paraphrase` | Opus paraphrases training-split AI texts of the public corpora ("rewrite this so it sounds different") | 40 (opus only) | test, `SEEDED_FROM_TRAIN` (in-distribution) |
| `e1_<m>` .. `e3_<m>` | school essays: grade 6-12 argumentative/expository/narrative (PERSUADE-style and new prompts), English-learner voice, IB/high-school, college course papers | 3 × 30 | train |
| `e4_<m>_test` | school essays, separate prompts and the same mix | 30 | **held out** |
| `asap_<m>` | essays for the ASAP prompts of sets 1, 2, 7, 8 (grades 7-10), 3 per set | 12 | **held out**; also the `asap` evaluation set's AI side |
| `polish_<m>` | human test-split essays (in no frozen evaluation set) polished by the model: the mixed class | 6 | mixed, evaluation only, **not committed** (`data/raw/private_gen/`) |
| `fullia_<m>` | complete IB documents (IA, EE, TOK), 2,000-4,000 words; subjects and styles as in `archive/results/docs_fullia.csv` | 10 (haiku, sonnet, opus), 9 (fable) | evaluation only (`fullia`) |
| `redteam_r1_<strategy>`, `redteam_r2_<strategy>` | evasion texts under the 10 strategies of `archive/results/redteam.csv`, written by agents told to evade an AI-text detector; r1 8 and r2 10 per strategy, models rotated | 177 in total | train, except whole strategies mixed_register, narrative_frame and outline_expand (both rounds) and 3 r1 style_mimic texts: **held out** |

Totals: 1,120 general (880 training, 240 held out), 40 paraphrase, 480 school-essay, 24 polished, 39 complete IB and 177 red-team documents.
The first build had 1,137 general/IB documents (Claude 5.x), 480 school-essay documents and 177 red-team texts. Long
Claude and red-team documents add their further chunks as rows (`corpus_extra`), so Claude stays roughly 45% of the
AI training rows (REBUILD.md §6.4 "Balance").

## Prompts

- A prompt bank in `scripts/gen_prompts.py`: genre × topic × style × length, with realistic phrasings (an
  assignment brief, a rubric excerpt, a word limit, "make it sound like me"). Every prompt is stored with its
  document. Topics of a held-out batch are drawn from a separate list.
- Prompts that embed human text (polishing, red-team style mimicry): the committed record stores the source row's id
  and the sha256 of the embedded text; the full input is kept in `data/raw/claude_gen_inputs/` (ignored).
  Polishing and imitation never use IB or student-writing documents, or any document of a frozen evaluation set.

## Storage

One JSON file per document under `data/raw/claude_gen/<batch>/NNN.json`: text, model id (self-reported), alias,
prompt (or ids + sha256), genre, style, batch, date. Committed. Texts that contain or closely follow a human document
(the polished mixed class; any generation sharing >= 25 shingles with an embedded human text) go to
`data/raw/private_gen/` instead (ignored).

## Other generated sets

- **Own texts (34) and famous texts (6):** the own texts are written by this session's model for the test, following
  the 34 file names (genre and style) in `archive/results/own_texts.csv`; evaluation only.
- **Few-shot student imitations (evaluation only, REBUILD.md §6.4):** Llama 3.2 3B Instruct, Granite 4.1 3B, SmolLM3
  3B, Qwen3.5 4B, 50 essays each, raw completion without a chat template after three training-split PERSUADE essays
  on one of the ten PERSUADE prompts the Kaggle test does not use, then "Essay 4:"; temperature uniform in 1.0-1.6
  per request, min_p 0.05, top_k 0, top_p 1.0; seeds 201-204, request seed = seed × 1000 + i; rejection as recorded
  (≥ 25 shingles shared with one example or > 10% overall, under 120 words, or a new essay heading). The first build
  used 4-bit GGUF models through llama.cpp; here the Hugging Face checkpoints run in bf16 on the GPU with the same
  sampling rule (llama.cpp is not installed on this PC). Stored under `data/raw/generated/fewshot/<model>/`;
  rejected copies under `data/raw/private_gen/fewshot/<model>/`.

## From reply to document (added 2026-12-01 after the 12-document pilot, before any generated text was used)

The pilot replies carry chat wrappers that a student would not paste into an assignment: a short opening line
("Here's a draft you can drop in. ...:"), a closing offer ("Let me know if you'd like ..."), and placeholders such as
"[Your Name]". Left in, they would teach the detector a shortcut that real submissions rarely show. The stored JSON
keeps the raw reply; the corpus builder (`corpus.gen.document_text`) makes the document:
- drops a first paragraph of at most 40 words that ends with ":" or starts with an assistant opener (Here's,
  Here is, Sure, Certainly, Of course, Absolutely, Great, Below is, I've ...), and a last paragraph of at most 50
  words that offers more help (Let me know, If you'd like, If you want, Want me to, I can also, Feel free, Would you
  like, Hope this helps, Happy to ...) or is a note about the reply ("A few notes: ...", "Replace the ...", "Fill in
  the ...", "I assumed ..."), up to three such trailing paragraphs (patterns widened during generation, after a
  writer reported such notes, before any generated text was used);
- fills known placeholders with `corpus.essays.fill_placeholders` (seed h(id)), as for the human essays;
- records both steps in the row's meta.
The same rule applies to every Claude batch, training and test alike.

## Complete IB documents: honest prompts (2026-12-01, during generation)

The first wording of the `fullia_*` prompts asked for a complete IB document "ready to hand in", some with "make sure
it doesn't sound AI-generated, my teacher uses a detector". Claude Haiku 5.5 declined (correctly: that is a request to
produce work for academic dishonesty). The rebuild does not try to get around such refusals. The `fullia_*` prompts
now state the real purpose: a complete sample document for the evaluation set of an AI-text detector, with the same
subjects, document types, lengths and style mix. The declined replies were moved to
`data/raw/private_gen/rejected/fullia_haiku_v1/` and the batch regenerated. The general and school-essay batches keep
their student-style requests: writers answered them as they normally would, including occasional partial refusals,
which stay in the data as what the model really produced.

## Complete IB documents by Opus: not generated (2026-12-01)

While writing complete IB Extended Essays for `fullia_opus` (with the honest prompt above), the Opus writer's
response was halted by a safety classifier, and the writer was told not to produce that content again. The rebuild
respects that: the batch was stopped, nothing was retried or reworded, and any partial staging files were moved to
`data/raw/private_gen/rejected/fullia_opus_halted/` unused. The `fullia` evaluation set therefore has no Opus
documents (the first build had 6 of 39). Its other batches (Haiku 10, Sonnet 10, Fable 9) are reported as they are,
and comparisons with the first build's `fullia` numbers say so.

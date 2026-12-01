# 003: Corpus design (M2-M3)

Written 2026-12-01, before any corpus row was built, any feature extracted or any model trained. It fixes how the
raw sources become corpus rows. The data audit (REBUILD.md §6.2) may remove rows for reasons it records, without
looking at scores. Any later change to these rules gets a new decision file whose criteria use OOF data only.

## 1. Corpus files and their order

One list, `corpus.corpora.CORPORA`, fixes the order. Every builder filters only against the corpora listed before
its own, so a rebuild is byte-identical (REBUILD.md §6.3):

1. `corpus_public`: the public datasets of DATA_SOURCES §2 that train or test at chunk level (section 2 below).
2. `corpus_frontier`: the 2025-26 frontier sources (DATA_SOURCES §3).
3. `corpus_student`: pre-ChatGPT student writing (one CV family).
4. `corpus_essays`: the school-essay corpus (REBUILD.md §6.3), built after the splice set.
5. Generated corpora (M3), in this order: `corpus_claude` (project Claude documents, one chunk each),
   `corpus_redteam`, `corpus_extra` (further chunks of Claude and red-team documents), `corpus_essays_claude`
   (round-13-style Claude school essays and the polished mixed class) and `corpus_extra_essays`.

Rows have the fields `id, text, label, split, source, subset, group, generator, domain, variant, meta`
(REBUILD.md §6.2). `id` is `<source>:<loader doc_id>` (frontier: `frontier:<loader>:<doc_id>`). `group` is
`<family>` or `<family>:<group of the doc>`, so a group never mixes datasets.

## 2. Roles of the public sources

Held-out test sources have no training rows; their test rows are the headline held-out set together with the
held-out generated batches (M3). The first build's held-out human rows came from these nine families
(`archive/results/by_test_set.csv`), and the rebuild keeps the same nine:

| role | sources |
|---|---|
| held-out test | ChatGPT-Detector-Bias, human_detectors, 2026-AI-DETECTOR-BENCHMARK, ai-polished-text, chatgpt-student-essay-study; frontier SlopBench, EditLens, MIRAGE, yt-script-benchmark; HumanizerBench's 5 unseen tools |
| train + in-distribution test | the essay sources via `corpus_essays` (DAIGT, OUTFOX, ELLIPSE, GEDE); truth-mirror, ghostbuster-data, ArguGPT; student writing; HumanizerBench's raw outputs and 12 seen tools |
| train only | every other DATA_SOURCES §2 dataset with usable text; frontier DNA-DetectLLM, EQ-Bench, lechmazur, slop-forensics |
| evaluation only (whole documents, `eval_docs`) | kaggle, persuade, ellipse, asap, slop, bias, humdet, bench2026, gedecmp, textbook, famous, ib (and M3: fullia, fewshot, own, mixed, asap Claude side) |
| not used | KarrAbstracts and AI-Humanizer-dataset (no source found, DATA_SOURCES §12); datasets whose loader yields no usable English documents (listed in the data report) |

HumanizerBench (clarified before the first build, once its loader showed the release: 6 monthly cycles, 189 source
samples, 19 tools, 11 of them in every cycle, no human texts): tools and source samples are both split, so held-out
outputs come from unseen tools on source texts that no training row uses ("split by tool on disjoint source texts",
FACTS §2.2). Tools sorted by `h(name)`: the last 30% (6 of 19) are held out. Samples sorted by `h(sample id)`: the
last 25% are held out. Held-out rows: held-out tools' outputs on held-out samples (cap 120). Training rows: raw
outputs and seen tools' outputs on the other samples (cap 720, of which whole sample groups of about 200 rows form
the seen-tool in-distribution test split).

Other clarifications from the loader reports (before the first build): EditLens rows come from its own test and
validation files only (`raid_10k.csv` is RAID's older text, `human_detectors.csv` repeats Russell et al.'s held-out
set and `nonnative_english.csv` is a comparison input). MIRAGE's polish and rewrite outputs are rewrites of human
text, so they are mixed (label -1) here and do not count as AI; its Chinese texts are not used. SlopBench's chunk
rows are drawn from all its English items; the `slop` evaluation set is its 811 essay items.

## 3. Rows per source (caps)

The first build's AI training rows were 45% Claude and 37% written by the project; REBUILD.md asks to keep that mix
until the parity verdict. Caps therefore follow the first build's sizes (FACTS §2.1-2.2, DATA_SOURCES §2-3,
by_test_set.csv) rather than what this PC could process:

- **Train-only public datasets:** at most 200 human and 150 AI documents each (mixed documents do not train).
- **Train + in-distribution test public datasets:** at most 500 human and 300 AI documents each, before the split.
- **Frontier training sources:** at most the first build's counts where known (DNA-DetectLLM 160 human / 300 AI,
  EQ-Bench 180 AI, lechmazur 250 AI, slop-forensics 170 AI), HumanizerBench 520 training + 200 seen-tool test rows.
- **Held-out test sources (chunk rows):** the first build's counts (by_test_set.csv): Liang 300/300, Russell
  150/150, bench2026 500/500, ai-polished 100 human, essay study 90/180, SlopBench 135/296, EditLens 75/225,
  MIRAGE 120/221, yt-script 20/20 (all available where fewer).
- **Selection within a cap** is stratified: each label's documents are grouped into strata by (generator, subset,
  variant), each stratum is ordered by `h(group)` (or `h(id)` without a group), then by id, and strata are taken
  round-robin in sorted order until the cap is reached. A candidate that fails the length rule or is a duplicate
  is skipped and the next one taken. Because every stratum uses the same group order, a group's documents tend to
  be taken together; splits are by group in any case (clarified before the first build: an earlier wording asked
  for whole groups, which the caps cannot guarantee).
- Mixed documents (label -1) are kept only in sources whose mixed class is an evaluation target, with split "mixed";
  they never train.

## 4. Documents to rows

- English only (`lang == "en"`).
- `normalize`, then the prose filter: a document needs at least 50 words of prose (`MIN_WORDS = 50`).
- Chunks are cut with `detector.chunking.chunk_text` and the observer's tokenizer, at most 256 tokens
  (`MAX_TOKENS = 256`), exactly as at inference.
- One chunk per document: `random.Random(h(id)).randrange(len(chunks))`; if that chunk has under 50 words the first
  chunk is used; if that too has under 50 words the document is dropped.
- Exact duplicates: key = crc32 of the lower-cased `\w+` tokens of the first 1,000 characters of the normalised
  document. The first occurrence in corpus order (then in loader order) is kept; a later duplicate is dropped and
  counted. Labels that disagree on one key are recorded for the audit.

## 5. Splits

- `h(s) = crc32(s.encode("utf-8"))` (`detector.textutil.h`).
- **Essays** (REBUILD.md §6.3): DAIGT rows by `h(text[:200]) % 4 == 0` → test; ELLIPSE by the same rule; OUTFOX
  essay ids and GEDE question ids as grouped units (`h(group) % 4 == 0` → test).
- **Other train + in-distribution test sources:** `h(unit) % 8 == 0` → test, where unit is the doc's group if it has
  one, else its id.
- **Student writing:** `h(anonymised document id) % 5 == 0` → test (about 20%, the first build had 732 OOF and 189
  test rows); every chunk of one document shares its split.
- Groups never straddle splits; builders assert it.

## 6. CV families and held-out rows

- `cv_family(group)`: the group's family prefix, with these merges (as in the first build): the four essay sources,
  the round-13-style Claude PERSUADE/ELLIPSE batches and `fewshot_gen:` groups form `school_essays`; all student
  writing forms `student_academic`.
- **Shared human sources.** Several research repositories reuse the same human corpora (XSum, SQuAD, WritingPrompts,
  PubMed, arXiv). Two training sources whose human rows share text (≥ 5% of one source's human documents have ≥ 5
  shared 8-word shingles with the other's) are merged into one CV family, transitively, so that no OOF score comes
  from a model trained on the same human documents. The merge is computed from text only, before training, and
  listed in the data report.
- `heldout_family(group)` keeps each `claude_gen` batch separate (REBUILD.md §6.7). A test row is held out when no
  training row shares its heldout_family and its subset is not in `SEEDED_FROM_TRAIN`.

## 7. Essay corpus and splice set

As REBUILD.md §6.3 and FACTS §2.3: the splice set is built first; OUTFOX essays it uses move to test; no GEDE test row
from a question with training rows; GEDE comparison-set questions move to test unless a corpus before
`corpus_essays` trains on them; no new row shares text (an `Index` hit, ≥ 5 shingles) with a row of an earlier
corpus; one random chunk per essay; output shuffled with `random.Random(1234)`, written atomically. Placeholders
(Generic_Name, Generic_School, ..., PROPER_NAME, ASAP's @PERSON1-style tags) are filled consistently per essay from
fixed name lists, the choice seeded by `h(text[:200])`.

**Splice set (`splice_eval.jsonl`, evaluation only, new).** 200 OUTFOX essay ids that have a human essay and a ChatGPT
essay, taken in `h(essay id)` order from ids not used by any earlier corpus. For each, the human essay's sentences are
kept except one contiguous block of about 40% of them (start chosen with `random.Random(h(id))`), which is replaced
by the same number of consecutive sentences of the ChatGPT essay for that id (start chosen the same way). Label -1,
`ai_spans` = character offsets of the inserted sentences. Scored for sentence-level AUROC (sentence local P(AI)
against "inside an AI span").

## 8. Evaluation-only sets built from public data (frozen in M2)

As FACTS §2.6 and REBUILD.md §6.6: `persuade` (1,000 DAIGT `persuade_corpus` essays, ≥ 150 words, crc32(text[:300])
order, rejected at ≥ 3 shared shingles with any row of the indexed essay datasets' corpus rows), `ellipse` (600, the
same rule over the ELLIPSE train and test files), `kaggle` (all released AI test essays and 1,500 of the human ones in
crc32 order; an essay is excluded when any corpus row has ≥ 50% of its shingles in it), `asap` human side (sets 1, 2,
7 and 8, 250 each in crc32(essay_id) order, Liang's 88 Hewlett essays excluded, tags filled), `slop`, `bias`,
`humdet`, `bench2026`, `gedecmp`, `textbook`, `famous`. Each set's ids are frozen in
`data/processed/eval_<set>_ids.json` the first time it is built; a frozen document that later shares text with a
training row aborts the evaluation run.

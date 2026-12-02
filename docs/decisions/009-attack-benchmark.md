# 009: a controlled attack benchmark (robustness to paraphrasing and small changes)

Written 2026-12-02, before any attacked text was generated or scored. The owner asked how far the detector can be
pushed, especially against paraphrasers and small changes meant to evade it.

## Why a new benchmark

The existing sets show robustness only by accident: each attacked text comes with its own base text, model and
domain, so a weak result cannot be blamed on the attack. B r3 on what exists (whole documents, 'likely'):
SlopBench's paraphrased and humanized essays 100%, Russell's paraphrased GPT-4o 97% and humanized o1-pro 83%,
GEDE's DIPPER paraphrases 45% (task essays 100%), HumanizerBench's unseen tools 52.5% (held-out chunks). This
benchmark applies every attack to the same base documents, so each row of its table measures one attack.

## Base documents (report-only sets; never trained on)

- AI (label 1), 613 documents: 25 per generator label of bench2026 (13 labels of 2023-25 models, web texts; 325),
  25 per generator
  of SlopBench's paired essays (six 2026 models; 150), Russell's unmodified GPT-4o / Claude / o1-pro articles (90), and
  the 48 Claude ASAP essays.
- Human (label 0), 400 documents: 150 bench2026 web texts, 100 SlopBench human essays (TOEFL / US 8th grade /
  college), 90 Russell articles, 60 ASAP essays.
- Within each stratum, documents in `h(id)` order that B r3 scored (at least 50 words of prose). The base id lists
  are frozen in `data/processed/attack_base_ids.json` (1,013 documents). (Corrected before any attack was generated:
  this file first said "ten models; 250" and "538" AI documents; bench2026 has 13 generator labels.)

## Attacks (fixed now)

Seeded by `h(attack + base id)`. "T" = may be used to train a later model; "H" = held out: never used for training
by any later decision, so it measures generalisation to unseen attacks.

| attack | what it does | applied to | T/H |
|---|---|---|---|
| homoglyph | 10% of Latin letters replaced by Cyrillic/Greek look-alikes | AI, human | T |
| zerowidth | a zero-width space inside 20% of words | AI, human | T |
| typo3 | one random character edit (swap, drop, double, keyboard neighbour) in 3% of words | AI, human | T |
| typo8 | the same in 8% of words | AI, human | H |
| synonym15 | 15% of content words replaced by a WordNet synonym | AI, human | T |
| synonym30 | 30% | AI, human | H |
| articles | 40% of "a/an/the" deleted | AI, human | H |
| shuffle | sentences shuffled within each paragraph (first sentence kept) | AI, human | H |
| para_qwen4b | Qwen3-4B paraphrases each paragraph ("Paraphrase ... keep meaning and length") | AI; human -> mixed | T |
| para_qwen4b_x3 | the same paraphrase applied three times (recursive paraphrasing) | AI | H |
| para_llama3b | Llama-3.2-3B-Instruct paraphrases each paragraph (another model family) | AI | H |
| humanize_mistral7b | Mistral-7B-Instruct-v0.3 rewrites each paragraph with a humanizer prompt (vary sentence length, plain words, some informality, avoid typical AI phrasing) | AI; human -> mixed | H |
| backtrans_phi4 | Phi-4-mini-instruct translates each paragraph to German and back | AI | H |
| dipper | DIPPER paraphraser (T5-XXL; lexical 60, order 60, 3-sentence windows with the previous output as context) | AI | H (DIPPER text from public datasets is already in training) |

LLM attacks: chat templates (Qwen3 thinking off), temperature 0.7, top-p 0.9, paragraph by paragraph (pieces of at
most about 200 words), reply wrappers ("Here is ...") removed by a fixed rule; DIPPER as in its reference code
(top-p 0.75). Human documents rewritten by an LLM are labelled mixed (-1): whether flagging them is right depends on
policy, so they are reported apart.

## Storage

Attacked texts derive from third-party documents (some copyrighted), so they are not committed: they live in
`data/raw/attacks/` (ignored), regenerable by `scripts/gen_attacks.py` (model revisions, prompts, seeds recorded).
Committed: the scripts, the frozen ids and a manifest of sha256 hashes of every attacked text.

## Report

Report-only, scored once per bundle: for each attack, the share of attacked AI documents flagged 'likely' and
'possibly' and the AUROC against the attacked (or unmodified) human documents, next to the unmodified baseline; for
human documents under each attack, the share flagged. No design decision looks at it; later decisions use OOF data
(for attack types marked T, applied to training rows).

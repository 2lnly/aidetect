# How far can an AI-text detector go? Robustness to paraphrasing and small changes

Written 2026-12-02 at the owner's request: assess the realistic potential of the detector, push it, and look at
methods that make evasion by paraphrasers, humanizers or small edits hard. Measurements are added as the decisions
they belong to finish (009 attack benchmark, 010 adversarial training, and the ones after).

## 1. What is possible in principle

- **The limit.** Sadasivan et al. (TMLR) bound the best possible detector by AUROC <= 1/2 + TV - TV^2/2, where TV
  is the total-variation distance between the human and the AI text distributions: an attacker who makes AI text
  indistinguishable from human text wins against any detector. Chakraborty et al. (ICML 2024) answer that whenever
  the distributions differ at all, enough text (or enough documents from one writer) makes them separable: the
  ceiling depends on length and on how much text per writer is available.
- **In practice the distributions are far apart.** Unmodified output of current chat models is detected almost
  perfectly by good detectors (this detector, B r3: AUROC 0.998, 1.000 and 0.999 on the 2026 benchmark, SlopBench and Russell et al.'s articles, docs/RESULTS.md).
  Off-the-shelf paraphrasers and humanizers move text, but their output is still model-written text with its own
  regularities. Adversarially trained detectors catch about 90-98% of it at 1-5% false positives on texts of about
  300 words or more (Pangram's DAMAGE study, COLING GenAIDetect 2025, arXiv:2501.03437: 98.3% TPR at 5% FPR on
  humanized essays; GPTZero's 2026 technical report, arXiv:2602.13042: 96.0% at 1% FPR on humanized text; Pangram on
  Russell et al.'s humanized o1-pro articles: 90.0% 'Highly Likely AI', 93.3% counting 'Possibly AI', in the
  published outputs; this detector, B r3: 83.3% 'likely', 100% 'possibly'; docs/COMPARISON.md).
- **Where it gets hard.**
  - Short texts (under about 50-100 words): too little evidence; this detector abstains under 50 words and warns
    under 150.
  - Adaptive attackers who query a detector and paraphrase until it says "human" (Cheng et al., NeurIPS 2025:
    -88% TPR at 1% FPR on zero-shot detectors, transferring to others), at a cost in text quality. Against
    adversarially trained classifiers the reported evasion is much lower (6.8% for a humanizer fine-tuned against
    Pangram's detector, DAMAGE).
  - Substantial human rewriting of an AI draft, AI translation of human writing, and AI grammar polishing of human
    writing: here "AI-generated" stops being well defined. The honest output is a degree of AI involvement, not a
    yes/no (EditLens, ICLR 2026, arXiv:2510.03154).
- **What character tricks can and cannot do.** Homoglyphs and zero-width characters are reversible by normalisation,
  which this detector does with a curated table (about 60 look-alikes; a 2026 study, arXiv:2610.18151, found curated
  tables restore detection while the full Unicode confusables list raises false positives). Typos, synonym swaps and
  paraphrase cannot be undone by preprocessing: they have to be learned.

## 2. Threat tiers and what answers each

| tier | example | what answers it | status here |
|---|---|---|---|
| T0 unmodified output | ChatGPT answer pasted as is | any good detector | AUROC 0.998-1.000 on unmodified 2023-26 models |
| T1 character tricks | homoglyphs, zero-width spaces, odd spaces | normalisation; report "obfuscation found" separately | normaliser in place; measured by decision 009 |
| T2 word-level noise | typos, synonym swaps, deleted articles | training on noised text of both classes (decision 010) | measured by 009, addressed by 010 |
| T3 model rewriting | paraphrasers (DIPPER, LLM prompts), humanizer prompts, back-translation, recursive paraphrasing | adversarial training on rewritten AI text; fine-tuned classifier; rewrite-based features | measured by 009, 010 adds Qwen paraphrases; held-out rewriters test generalisation |
| T4 mixed authorship | AI polishing human text, human editing AI drafts | graded AI-involvement score, sentence-level evidence, "mixed" verdicts | sentence windows exist; graded target not yet |
| T5 adaptive attacker | humanizer tuned against this detector | adversarial training with detector-guided attacks; ensembles; never claiming certainty | not addressed |
| (any) per-writer evidence | the same student's earlier essays | writer-consistency (style embedding against known texts) | not addressed (product decision) |

## 3. Methods: what the literature reports and what is new here

From a survey of 2023-2026 work (sources in brackets; numbers as reported, marked where they could not be
verified), ranked by expected value for this detector:

1. **Adversarial data engine** (DAMAGE; Pangram technical report arXiv:2402.14873, hard-negative mining cut held-out
   FPR 100-1000x; GPTZero 2026). Run paraphrasers, humanizers, back-translation and word-level attacks on AI training
   text (label AI) and the word-level ones on human text (label human), mine false positives from large human pools.
   *Here:* decision 010 (first step: typos, WordNet synonyms, Qwen paraphrases). New: human-side noise, the
   score-only baseline that measures the gain out of fold.
2. **Fine-tuned classifier as a stack input** (COLING 2025 GenAI Detection Task 3, arXiv:2501.08913: the robust
   systems were all fine-tuned, 97.7% TPR at 5% FPR vs Binoculars 71.3%; arXiv:2610.18151: synonym swaps cut
   Binoculars' TPR at 1% FPR from 0.74 to 0.30 while trained classifiers barely moved). The stack's zero-shot
   statistics lose signal under word-level attacks; a classifier fine-tuned on attacked text learns invariances the
   stack cannot. *Here:* next decision (REBUILD.md §10 item 5).
3. **Tuning the reader models themselves** (ImBD, AAAI 2025, arXiv:2412.10432; DetectAnyLLM 2025, numbers
   unverified). *Here:* not started; overlaps with 2.
4. **Two-sided robustness testing** (arXiv:2610.18151: none of 39 one-sided robustness gains survived when human
   text was attacked too). *Here:* decision 009 attacks human text as well and reports false positives under attack.
5. **Rewrite-based features** (Raidar, ICLR 2024; L2R, ACL 2025; L2D, ICLR 2026 arXiv:2601.21895: AUC 0.948 vs
   0.618-0.890 for zero-shot and tuned scorers): how much an LLM changes a text when asked to rewrite it. New signal
   type, 10-100x the current scoring cost; false positives on polished non-native writing unverified.
6. **Graded AI involvement and mixed text** (EditLens; GPTZero 2026 three-class training). Main value: fewer false
   accusations on lightly polished human writing.
7. **Writer consistency** (Soto et al., ICLR 2024, arXiv:2401.06712: style embeddings with 10 examples, partial AUC
   0.958 below 1% FPR vs 0.775 for the best zero-shot baseline). Needs the writer's earlier texts; a product decision.
8. **Reference answers for a known prompt** (Krishna et al., NeurIPS 2023 retrieval defence; OUTFOX in-context
   attacks, AAAI 2024): generate AI answers to the assignment prompt and compare. False-positive risk unverified.
9. **Reader diversity** (all readers here are Qwen3; MOSAIC, ACL Findings 2025) and intrinsic dimension (PHD,
   NeurIPS 2023: stable under DIPPER but weak). Decision 007 tried a larger Qwen pair.

Not pursued: watermark detection (SynthID-Text is Google-only and reportedly fragile under paraphrase), and
base-vs-instruct "implicit reward" scoring (largely the assistant-context gain and Binoculars already here).

## 4. Measurements

### 4.1 Out of fold (training data; what decisions may use)

Attacked versions of every training row (decision 010: typos at 3% of words, WordNet synonyms for 15% of content
words, a Qwen3-4B paraphrase of AI rows), scored out of fold. AUROC of attacked AI rows against the original human
rows (clean AI rows: 0.941):

| attack on AI rows | B r3 configuration (Z1) | + adversarial training (V1, decision 010) | + fine-tuned encoder (E1, decision 011) |
|---|---|---|---|
| Qwen3-4B paraphrase | 0.979 | 0.976 | 0.977 |
| typos (3% of words) | 0.902 | 0.922 | 0.905 |
| synonym swaps (15% of content words) | 0.865 | 0.904 | 0.869 |
| (clean rows, all) | 0.941 | 0.939 | 0.940 |

- **LLM paraphrasing is not the weak point.** A paraphrased AI text is *easier* to separate from human text than
  the original: the paraphraser is itself a language model and smooths away the quirks of the generator.
- **Word-level noise is.** Synonym swaps and typos push AI text away from what a language model expects, which is
  what the zero-shot statistics read as "human".
- **Adversarial training helps against it, at a price.** Training the stack on the attacked rows recovers part of
  the loss (synonyms 0.865 -> 0.904, typos 0.902 -> 0.922) but costs clean separation (0.941 -> 0.939) and moves
  the scores so that the thresholds, which must hold on pre-ChatGPT student coursework, rise sharply; at its own
  thresholds the trained model flags fewer AI texts. Decision 010's pre-registered criteria were not met.
- **A fine-tuned encoder adds nothing here.** ModernBERT-base fine-tuned on the clean and attacked rows reaches
  0.916 alone and does not improve the stack (decision 011, not adopted).
- **Pre-ChatGPT student coursework is the binding constraint.** In both candidates, the thresholds were set by
  student writing: whatever makes AI text look more AI-like also makes polished human coursework look more AI-like,
  and the threshold that protects students absorbs the gain.

Explored and dropped before a decision (training rows only; `scripts/explore_fingerprint_lib.py`): a
"synonym-swap fingerprint", counting words that are not the reader model's prediction but a WordNet synonym of one
of its top-k predictions. It detects that a text was synonym-swapped (AUROC 0.91 for swapped against clean text, top
20) but not who wrote it: swapped human text looks the same as swapped AI text (AUROC 0.48), and the
"prediction or synonym" rate of swapped AI text falls to the human level because a swap also disturbs the next
words' context. It could flag "synonym substitution suspected" as an evasion signal, like homoglyphs, but non-native
writers who use a thesaurus would trip it too.

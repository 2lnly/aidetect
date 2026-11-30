# `docs/datasets_catalog.md`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Catalogue of the datasets surveyed and used.
* Known: 3 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [114] `grep -n "truth-mirror" docs/datasets_catalog.md | head -3`

## Fragments, in file order

*Lines 1-17: missing.*

### Line 18 (from [114])

````markdown
| 4 | HART / truth-mirror (2-D detection benchmark incl. RAID subset + TOEFL non-native) (`truth-mirror`) | E M N P X | 12,091 (12,079) | 20,091 | 8,000 | 261 / 249 | claude-3-5-sonnet-20241022, gpt-3.5-turbo-0125, gemini-1.5-pro-002, gpt-4o-2024-11-20, qwen2.5-72b-instruct, llama-3.3-70b-instruct ... | PERSUADE student essays (with demographics in note), arXiv, WritingPrompts, news (en/ar/es/fr/zh); RAID domain... | MIT (repo) | 1 |
````

*Lines 19-54: missing.*

### Line 55 (from [114])

````markdown
- `truth-mirror` (HART): GPT-4o-2024-11, Claude-3.5-Sonnet, Gemini-1.5-Pro, Qwen2.5-72B, Llama-3.3-70B on PERSUADE essays, arXiv, stories, news (+5 languages), with "rephrase" (human content / AI wording) levels; plus an 8k RAID sample with attacks and the TOEFL-91 non-native set.
````

*Lines 56-64: missing.*

### Line 65 (from [114])

````markdown
- Essays: `LLM-AI-Generated-Text-Detection` (DAIGT-v2: 27k human PERSUADE essays + 17.5k AI), `OUTFOX` (15.4k student essays each aligned with ChatGPT/davinci-003/Flan-T5 essays + evasion attacks), `truth-mirror` essay split, `GEDE` (BAWE/PERSUADE/AAE), `ghostbuster-data` essay (IvyPanda essays, ChatGPT + Claude), `BiScope` Essay, `ArguGPT` (4.5k AI argumentative essays; human side not released), `chatgpt-student-essay-study` (90 essayforum essays + GPT-3.5/GPT-4), `ChatGPT-Detector-Bias` (TOEFL, Hewlett 8th grade, college essays), `stylometric-ai-detection` (2,173 GPT-4o-mini long essays, AI-only), `ArGPT`.
````

*Line 66 onwards: missing (length of the file unknown).*

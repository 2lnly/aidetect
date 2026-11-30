# `scripts/run_fewshot_gen.sh`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Few-shot generation runner over the four local GGUF models.
* Known: 12 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [861] `head -12 scripts/run_fewshot_gen.sh`

## Fragments, in file order

### Lines 1-12 (from [861])

````sh
#!/bin/sh
# Few-shot student-imitation essays from the four local GGUF models in turn (scripts/gen_fewshot.py), after the
# Kaggle document-level scoring has finished (so the comparison is not slowed down). Ends with "fewshot generation
# done" only if every model's run succeeded, otherwise "fewshot generation FAILED".
#   setsid nohup sh scripts/run_fewshot_gen.sh > data/raw/fewshot_gen/run.log 2>&1 < /dev/null &
cd /home/user/ai-detector
PY=/opt/aienv/bin/python
until $PY -I -c "import json,sys; sys.exit(0 if 'summary' in json.load(open('results/docs_eval/kaggle__bundle.json')) else 1)" 2>/dev/null; do sleep 120; done
fail=0
run() { nice -n 10 $PY scripts/gen_fewshot.py --model "$1" --name "$2" --n "$3" --seed "$4" --threads 2 --port "$5" || { echo "run $2 failed: exit $?"; fail=1; }; }
run models/gen-llama3.2-3b/model.gguf llama3.2-3b 50 201 8191
run models/gen-granite4.1-3b/granite-4.1-3b-Q4_K_M.gguf granite4.1-3b 50 202 8192
````

*Line 13 onwards: missing (length of the file unknown).*

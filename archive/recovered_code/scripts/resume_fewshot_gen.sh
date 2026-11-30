#!/bin/sh
# After run_fewshot_gen.sh (pid $1) has ended: resume every model run with fewer than 50 files (gen_fewshot.py
# skips the essays it has), then report the outcome on run.log's last status line as run_fewshot_gen.sh does.
#   setsid nohup sh scripts/resume_fewshot_gen.sh <pid> >> data/raw/fewshot_gen/run.log 2>&1 < /dev/null &
cd /home/user/ai-detector
PY=/opt/aienv/bin/python
while kill -0 "$1" 2>/dev/null; do sleep 60; done
fail=0
for spec in "models/gen-llama3.2-3b/model.gguf llama3.2-3b 201 8191" \
            "models/gen-granite4.1-3b/granite-4.1-3b-Q4_K_M.gguf granite4.1-3b 202 8192" \
            "models/gen-smollm3/model.gguf smollm3-3b 203 8193" \
            "models/gen-qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf qwen3.5-4b 204 8194"; do
    set -- $spec
    n=$(ls data/raw/fewshot_gen/$2/ 2>/dev/null | grep -c '\.json$')
    if [ "$n" -lt 50 ]; then
        echo "resuming $2 ($n of 50)"
        nice -n 10 $PY scripts/gen_fewshot.py --model "$1" --name "$2" --n 50 --seed "$3" --threads 2 --port "$4" || { echo "resume $2 failed"; fail=1; }
    fi
done
if [ $fail = 0 ]; then echo "fewshot generation done (after resume) $(date)"; else echo "fewshot generation FAILED (resume) $(date)"; fi

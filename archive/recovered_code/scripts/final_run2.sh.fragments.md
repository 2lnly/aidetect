# `scripts/final_run2.sh`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): School-essay round pipeline (October 2026).
* Known: 30 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [162] `head -30 scripts/final_run2.sh; cat scripts/extract_essays.sh | head -30; grep -n "add_argument" ...; sed -n 1,25p scripts/exp_essay_weight.py`
* [167] `grep -rn "assistant__qwen3-0.6b.essays" scripts/ docs/`

## Fragments, in file order

### Lines 1-30 (from [162], [167])

````sh
#!/bin/sh
# School-essay round (October 2026), run after corpus_r13.jsonl / corpus_extra_r13.jsonl exist and are listed in
# final_train.CORPORA (and audit_overlap / fix_html_rows):
#   PairScorer + assistant features for round 13/14 -> merged assistant store -> audit -> the previous shipped model
#   kept as results/bundle_B_r12 -> models A and B retrained -> every evaluation of the new bundle -> the old model
#   re-scored on the new test rows -> essay report, same-item comparison, RESULTS.md, dashboard tables.
#   setsid nohup sh scripts/final_run2.sh <pid of the essay assistant extraction> > results/final_run2.log 2>&1 &
#   (FROM=train: skip features and audit; FROM=eval: also skip training)
set -e
cd /home/user/ai-detector
PY=/opt/aienv/bin/python
P=data/processed
F=results/feats
AUX=$F/assistant__qwen3-0.6b.final2.pkl

if [ "${FROM:-features}" = features ]; then
sh scripts/extract_essays.sh corpus_r13
sh scripts/extract_essays.sh corpus_extra_r13
$PY scripts/extract_assistant.py --corpora $P/corpus_r13.jsonl,$P/corpus_extra_r13.jsonl \
    --feats "$F/corpus_r13__qwen3.pkl,$F/corpus_extra_r13__qwen3.pkl" --threads 2 \
    --also-done $F/assistant__qwen3-0.6b.final.pkl --out $F/assistant__qwen3-0.6b.r13.pkl > $F/assistant_r13.log 2>&1
while kill -0 "$1" 2>/dev/null; do sleep 60; done  # the essay rows' assistant extraction (started separately)
$PY scripts/extract_assistant.py --corpora x --feats x \
    --merge $F/assistant__qwen3-0.6b.final.pkl,$F/assistant__qwen3-0.6b.essays.pkl,$F/assistant__qwen3-0.6b.r13.pkl --out $AUX
$PY -I - "$AUX" <<'EOF'
import json, pickle, sys
sys.path.insert(0, "/home/user/ai-detector/scripts")
from extract_assistant import records
from final_train import CORPORA, feature_files
ids = {json.loads(line)["id"] for c in CORPORA for line in open(c)}
````

*Line 31 onwards: missing (length of the file unknown).*

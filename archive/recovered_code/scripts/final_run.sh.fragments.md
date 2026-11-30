# `scripts/final_run.sh`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): 'Final run, after feature extraction has finished' (its header): assistant-store merge, audit, models A and B, evaluations, baselines, experiments, RESULTS.md and dashboard tables. It writes `assistant__qwen3-0.6b.final.pkl` (lines 11-15), which scripts/final_run2.sh reuses; which bundle it last produced is not stated.
* Known: 47 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [424] `cat scripts/final_run.sh | head -40; grep -n "add_argument" scripts/run_baselines.py; grep -n "CORPORA\|def main\|dry" scripts/build_essays.py`
* [521] `grep -n "final_train.py\|eval_bundle.sh\|run_baselines\|baseline\|exp_\|make_results\|export_dashboard\|audit_overlap" scripts/final_run.sh | cut -c1-160`

## Fragments, in file order

### Lines 1-40 (from [424], [521])

````sh
#!/bin/sh
# Final run, after feature extraction has finished:
#   assistant features merged (coverage checked) -> audit re-run and checked -> models A and B (final_train.py)
#   -> every evaluation of the shipped bundle (eval_bundle.sh) -> baselines on the same rows -> experiments
#   -> RESULTS.md and dashboard tables.
#   sh scripts/final_run.sh > results/final_run.log 2>&1      (FROM=train: skip merge and audit; FROM=eval: also skip training)
set -e
cd /home/user/ai-detector
PY=/opt/aienv/bin/python
F=results/feats
AUX=$F/assistant__qwen3-0.6b.final.pkl

if [ "${FROM:-merge}" = merge ]; then
$PY scripts/extract_assistant.py --corpora x --feats x \
    --merge $F/assistant__qwen3-0.6b.base.pkl,$F/assistant__qwen3-0.6b.pkl,$F/assistant__qwen3-0.6b.s1.pkl --out $AUX
$PY -I - "$AUX" <<'EOF'
import json, pickle, sys
sys.path.insert(0, "/home/user/ai-detector/scripts")
from extract_assistant import records
from final_train import CORPORA, feature_files
ids = {json.loads(line)["id"] for c in CORPORA for line in open(c)}
have = {r["id"] for r in records(feature_files())} & ids
aux = set(pickle.load(open(sys.argv[1], "rb"))["scores"])
missing = have - aux
print(f"rows with PairScorer features {len(have)}, without assistant features {len(missing)}")
if len(missing) > 50:
    raise SystemExit("assistant features lag behind: let extract_assistant.py finish first")
EOF
echo "STEP merge done $(date)"

$PY -I scripts/audit_overlap.py > results/audit_final.log 2>&1
$PY -I - <<'EOF'
import json
a = json.load(open("/home/user/ai-detector/data/processed/audit.json"))
h = [i for i in a["exclude"] if i.endswith(":h")]
hd = [i for i in a["exclude"] if i.startswith("human_detectors:")]
print("exclude", len(a["exclude"]), a["exclude_reasons"], "drop_train", len(a["drop_train"]), "':h' excluded", h)
assert set(h) <= {"SeqXGPT:d3997a0d:27087:c:h"}, h
assert not hd, hd
assert a["exclude_reasons"]["unresolved_chunk_artefact"] <= 30, a["exclude_reasons"]
````

*Lines 41-45: missing.*

### Line 46 (from [521])

````sh
$PY scripts/final_train.py --aux $AUX > results/reports/final.log 2>&1
````

*Lines 47-49: missing.*

### Line 50 (from [521])

````sh
sh scripts/eval_bundle.sh bundle final
````

*Lines 51-52: missing.*

### Lines 53-54 (from [521])

````sh
$PY scripts/eval_baselines.py --report results/reports/final_B.json --out results/reports/baselines.json \
    > results/reports/baselines.log 2>&1
````

*Lines 55-56: missing.*

### Line 57 (from [521])

````sh
$PY scripts/exp_generalize.py --corpus "$C" --feats "$FE" --aux $AUX --out results/reports/experiments.json \
````

*Lines 58-61: missing.*

### Lines 62-63 (from [521])

````sh
$PY scripts/make_results.py --report results/reports/final_B.json --bundle-tag bundle --scores-tag final
$PY scripts/export_dashboard.py --scores-tag final
````

*Line 64 onwards: missing (length of the file unknown).*

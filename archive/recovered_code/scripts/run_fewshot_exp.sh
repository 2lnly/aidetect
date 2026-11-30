#!/bin/sh
# Few-shot student-imitation experiment, after scripts/run_fewshot_gen.sh: corpora -> PairScorer and assistant
# features (results/feats_exp, outside final_train.feature_files()) -> exp_fewshot.py twice (separate processes;
# training is not bit-reproducible across processes). Training waits for final_run2.sh to finish (memory).
#   setsid nohup sh scripts/run_fewshot_exp.sh > results/exp/fewshot.log 2>&1 < /dev/null &
set -e
cd /home/user/ai-detector
PY=/opt/aienv/bin/python
F=results/feats_exp
P=data/processed
# the last status line decides (a failed run can be resumed and then reported done)
until grep -q "fewshot generation \(done\|FAILED\)" data/raw/fewshot_gen/run.log 2>/dev/null; do sleep 120; done
if grep "fewshot generation \(done\|FAILED\)" data/raw/fewshot_gen/run.log | tail -1 | grep -q FAILED; then
    echo "generation failed: not running"; exit 1
fi
$PY scripts/build_fewshot_corpus.py
mkdir -p $F
# Kaggle rows whose features were extracted before generation ended (rows.jsonl: the rows they were made for) must
# be the rows just rebuilt, or extract.py would skip their ids with features of other text
if [ -f $F/corpus_kaggle_eval.rows.jsonl ] && ! cmp -s $P/corpus_kaggle_eval.jsonl $F/corpus_kaggle_eval.rows.jsonl; then
    echo "corpus_kaggle_eval.jsonl differs from the rows of the early features: not running"; exit 1
fi
PAIR="--observer models/qwen3-0.6b --performer models/qwen3-1.7b --max-tokens 256"
for N in corpus_fewshot corpus_kaggle_eval; do
    nice -n 5 $PY scripts/extract.py --data $P/$N.jsonl $PAIR --out $F/${N}__qwen3.pkl --threads 2 > $F/$N.log 2>&1
    echo "STAGE PairScorer $N done $(date)"
done
# assistant_kaggle.pkl: the Kaggle rows' assistant features, extracted early (their ids are skipped here)
nice -n 5 $PY scripts/extract_assistant.py --corpora $P/corpus_fewshot.jsonl,$P/corpus_kaggle_eval.jsonl \
    --feats $F/corpus_fewshot__qwen3.pkl,$F/corpus_kaggle_eval__qwen3.pkl --threads 2 \
    --also-done $F/assistant_kaggle.pkl --out $F/assistant_fewshot.pkl > $F/assistant.log 2>&1
MERGE=results/feats/assistant__qwen3-0.6b.final2.pkl,$F/assistant_fewshot.pkl
[ -f $F/assistant_kaggle.pkl ] && MERGE=$MERGE,$F/assistant_kaggle.pkl
$PY scripts/extract_assistant.py --corpora x --feats x --merge $MERGE --out $F/assistant_merged.pkl
$PY -I - $F/assistant_merged.pkl $P/corpus_fewshot.jsonl $P/corpus_kaggle_eval.jsonl <<'EOF'
import json, pickle, sys
have = set(pickle.load(open(sys.argv[1], "rb"))["scores"])
missing = [json.loads(l)["id"] for c in sys.argv[2:] for l in open(c) if json.loads(l)["id"] not in have]
print("experiment rows without assistant features:", len(missing), missing[:5])
if missing:
    raise SystemExit(1)
EOF
echo "STAGE features done $(date)"
until grep -q "STEP results done" results/final_run2_eval.log; do sleep 120; done
$PY scripts/exp_fewshot.py --aux $F/assistant_merged.pkl --variants base,fewshot
$PY scripts/exp_fewshot.py --aux $F/assistant_merged.pkl --variants base,fewshot --run-tag _r2
echo "STAGE experiment done $(date)"

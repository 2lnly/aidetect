#!/bin/sh
# PairScorer features for the school-essay corpus (corpus_essays.jsonl, scripts/build_essays.py). One process, 2 threads.
#   sh scripts/extract_essays.sh [corpus_name] > results/feats/<name>.chain.log 2>&1
cd /home/user/ai-detector
PY=/opt/aienv/bin/python
F=results/feats
N=${1:-corpus_essays}
PAIR="--observer models/qwen3-0.6b --performer models/qwen3-1.7b --max-tokens 256"
DONE=$(ls $F/corpus_*__qwen3.pkl $F/corpus_*__qwen3.pkl.part 2>/dev/null | grep -v "/${N}__" | tr '\n' ',' | sed 's/,$//')
nice -n 5 $PY scripts/extract.py --data data/processed/$N.jsonl $PAIR --out $F/${N}__qwen3.pkl --threads 2 \
    --also-skip "$DONE" > $F/${N}.log 2>&1
echo "STAGE $N done $(date)"

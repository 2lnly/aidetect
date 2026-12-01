"""Build one evaluation-only document set and freeze its ids (corpus/evalsets.py; decision 003 §8).

  .venv/bin/python -I scripts/build_eval_sets.py --set persuade      (one set per run)

Sets: persuade, ellipse, kaggle, asap_human, slop, bias, humdet, bench2026, gedecmp. The essay sets (persuade,
ellipse, kaggle) need the corpora to exist first (they exclude essays that share text with corpus rows).
"""
import argparse

from corpus.evalsets import BUILDERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=sorted(BUILDERS))
    BUILDERS[ap.parse_args().set]()


if __name__ == "__main__":
    main()

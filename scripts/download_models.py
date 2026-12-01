"""Download the reader models at pinned revisions.

  .venv/bin/python -I scripts/download_models.py               (the shipped pair: REBUILD.md §4.3, current 2026-11-30)
  .venv/bin/python -I scripts/download_models.py --larger      (also the decision 007 candidates, current 2026-12-01)
"""
import argparse
import os

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = [("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "models/qwen3-0.6b"),
          ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "models/qwen3-1.7b")]
LARGER = [("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "models/qwen3-4b"),
          ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "models/qwen3-8b")]
# safetensors and configs only: no pickled weights, no repository code
PATTERNS = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges*", "vocab*", "*.jinja"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--larger", action="store_true")
    args = ap.parse_args()
    for repo, rev, d in MODELS + (LARGER if args.larger else []):
        print(repo, rev, snapshot_download(repo, revision=rev, local_dir=os.path.join(ROOT, d),
                                           allow_patterns=PATTERNS), flush=True)

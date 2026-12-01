"""Download the two reader models at the revisions pinned in REBUILD.md §4.3 (current on 2026-11-30).

  .venv/bin/python -I scripts/download_models.py
"""
import os

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = [("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "models/qwen3-0.6b"),
          ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "models/qwen3-1.7b")]

if __name__ == "__main__":
    for repo, rev, d in MODELS:
        print(repo, rev, snapshot_download(repo, revision=rev, local_dir=os.path.join(ROOT, d)), flush=True)

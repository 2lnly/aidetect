"""Models of the attack benchmark (decision 009), at pinned revisions, safetensors and configs only (no pickled
weights, no repository code). Files go to /data/aidetect/models/<name> (the root SSD is kept free) with a link at
models/attack/<name>. Also the WordNet data for the synonym attacks.

  .venv/bin/python -I scripts/download_attack_models.py
"""
import os

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE = "/data/aidetect/models"
MODELS = [  # (repo, revision current on 2026-12-02, name, extra patterns)
    ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95", "llama-3.2-3b-instruct", []),
    ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", "phi-4-mini-instruct", []),
    ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", "mistral-7b-instruct-v0.3", []),
    ("kalpeshk2011/dipper-paraphraser-xxl", "c1fbf7a958a2aab022e9e6f81f7a3139f9e6ee3c", "dipper-paraphraser-xxl", []),
    ("google/t5-v1_1-xxl", "3db67ab1af984cf10548a73467f0e5bca2aaaeb2", "t5-v1_1-xxl-tokenizer", ["spiece.model"]),
]
PATTERNS = ["*.json", "tokenizer*", "*.jinja", "*.txt"]


def main():
    os.makedirs(os.path.join(ROOT, "models", "attack"), exist_ok=True)
    for repo, rev, name, extra in MODELS:
        weights = [] if name.endswith("-tokenizer") else ["model*.safetensors", "*.safetensors.index.json"]
        d = os.path.join(STORE, name)
        snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=PATTERNS + weights + extra)
        link = os.path.join(ROOT, "models", "attack", name)
        if not os.path.islink(link):
            os.symlink(d, link)
        print(repo, rev, d, flush=True)
    import nltk
    for pkg in ("wordnet", "omw-1.4"):
        nltk.download(pkg, download_dir="/data/aidetect/nltk_data", quiet=True)
    print("wordnet ->", "/data/aidetect/nltk_data")


if __name__ == "__main__":
    main()

# Environment of the rebuild

Recorded 2026-12-01 (milestone M0).

## Machine

| item | value |
|---|---|
| OS | Arch Linux, kernel 7.2.7-arch1-1 (x86_64) |
| CPU | AMD Ryzen Threadripper PRO 9965WX, 24 cores / 48 threads |
| RAM | 125 GB, no swap |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB VRAM (about 10 GB used by the desktop) |
| NVIDIA driver | 615.71.09 (CUDA UMD 13.4); system CUDA toolkit 13.4 |
| Free disk at start | about 99-110 GB on `/` (the plan asks for at least 60 GB) |

The first build ran on 4 CPU cores, 15-16 GB of RAM and no GPU (FACTS §1.1).

## Python

- Python 3.12.14 (installed by `uv python install 3.12`), virtual environment `.venv` made with `uv venv --python 3.12`.
- Packages are installed with `uv pip install --python .venv/bin/python ...`. The venv has no `pip` module; freeze with
  `uv pip freeze --python .venv/bin/python --exclude-editable`.
- PyTorch is the CUDA 13.0 build from `https://download.pytorch.org/whl/cu130` (torch 2.14.1+cu130). That index is
  the `--extra-index-url` line at the top of `requirements.lock.txt`; re-add it after every re-freeze.
- Key versions: torch 2.14.1+cu130, transformers 5.24.1, scikit-learn 1.9.1, lightgbm 4.7.0, numpy 2.5.5,
  scipy 1.18.1, pandas 3.1.2, huggingface-hub 2.5.0, fastapi 0.165.0, uvicorn 0.55.0, pypdf 7.2.0, python-docx 1.2.0.
  The full list is `requirements.lock.txt`.
- The package is installed editable (`uv pip install --python .venv/bin/python -e .`), so `python -I` can import
  `detector`.

Install from scratch:

```bash
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
uv pip install --python .venv/bin/python -e .
```

## Reader models

| role | repository | revision | local directory |
|---|---|---|---|
| observer O | Qwen/Qwen3-0.6B | c1899de289a04d12100db370d81485cdf75e47ca | `models/qwen3-0.6b` |
| performer P | Qwen/Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | `models/qwen3-1.7b` |

Downloaded with `scripts/download_models.py` (`huggingface_hub.snapshot_download` at the pinned revisions).

## Device and dtype (one setting for training features and inference)

- **Device:** `cuda` (the RTX PRO 6000). CPU works too, but a bundle's features must come from the device and dtype
  it records (REBUILD.md §4.3).
- **dtype:** `float32` for both models, with TF32 matmuls switched off (`torch.backends.cuda.matmul.allow_tf32 =
  False`, `torch.backends.cudnn.allow_tf32 = False`), so that the vocabulary sums (μ_AB, s²_AB) are not computed at
  reduced precision. The models are small (0.6B and 1.7B), so float32 fits easily.
- The scorer stores `device`, `dtype`, the model directories and their revisions in every feature file and in the
  bundle; the detector warns when it runs with a different setting than the bundle was trained with.

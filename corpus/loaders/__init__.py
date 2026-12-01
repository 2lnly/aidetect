"""Raw dataset loaders. Each module `corpus/loaders/<name>.py` defines

    SOURCE = "<directory under data/raw>"
    CORPUS_SOURCE = "<value of the corpus rows' `source` field>"   (defaults to SOURCE)
    FAMILY = "<heldout/CV family prefix>"                          (defaults to CORPUS_SOURCE)
    def load(path):  # path = absolute path of data/raw/SOURCE
        yield doc(...)  # corpus.loaders._util.doc

Loaders only read data files (json, jsonl, csv, tsv, txt, parquet, xlsx, sqlite, gz/zip/zst archives). They never
execute anything from the dataset (no pickle, torch.load, np.load(allow_pickle=True), imports or subprocesses) and
never use the network. Run them under `python -I` (scripts/check_loader.py).
"""
import importlib
import os
import pkgutil

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "raw")


def names():
    here = os.path.dirname(os.path.abspath(__file__))
    return sorted(m.name for m in pkgutil.iter_modules([here]) if not m.name.startswith("_"))


def get(name):
    return importlib.import_module(f"corpus.loaders.{name}")


def load(name):
    """Iterate the docs of loader `name`, with `source` and `family` filled in."""
    mod = get(name)
    src = getattr(mod, "CORPUS_SOURCE", mod.SOURCE)
    fam = getattr(mod, "FAMILY", src)
    for d in mod.load(os.path.join(RAW, mod.SOURCE)):
        d["source"], d["family"], d["loader"] = src, fam, name
        yield d

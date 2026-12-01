"""Raw dataset loaders. Each module `corpus/loaders/<name>.py` defines

    SOURCE = "<directory under data/raw>"
    CORPUS_SOURCE = "frontier"        (only for the 2025-26 frontier collection; rows' source is otherwise SOURCE)
    FAMILY = "frontier:<owner>"       (frontier only; otherwise the family is SOURCE)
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
    # rows' `source` is the data/raw directory name (as in the first build and ESSAY_SOURCES); only the frontier
    # collection overrides it with "frontier" and a per-owner FAMILY
    src = "frontier" if getattr(mod, "CORPUS_SOURCE", None) == "frontier" else mod.SOURCE
    fam = getattr(mod, "FAMILY", src) if src == "frontier" else src
    for d in mod.load(os.path.join(RAW, mod.SOURCE)):
        d["source"], d["family"], d["loader"] = src, fam, name
        yield d

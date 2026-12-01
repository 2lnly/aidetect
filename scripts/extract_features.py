"""Feature extraction for every corpus row (REBUILD.md §7): PairScorer passes, direct features, hidden states.

  .venv/bin/python -I scripts/extract_features.py --corpora corpus_public,corpus_frontier,... [--batch 64]
      [--observer qwen3-0.6b --performer qwen3-1.7b] [--scorer-batch 16] [--limit N]

--observer / --performer name directories under models/ (decision 007 tries qwen3-4b / qwen3-8b); each reader
pair writes its own feature files (the scorer key is in the file name). --limit N extracts at most N rows per
corpus (a throughput benchmark; the rows written are valid and a later run continues from them).

Resumable: results are appended to results/feats/<corpus>__<scorer key>.pkl.part, one pickled record per row:
{"id", "sha256" (of the row text), "feats" (zs, aux and sty features), "hid" (8 pooled hidden states, float16),
"slim" (per-token arrays the sentence window model needs)}. A row whose id is already in the stream with the same
text sha is skipped; a row whose text changed is recomputed (readers keep the last record per id and check the
sha, so stale features are never used). The scorer configuration is written to <file>.meta.json. These pickles are
written by this script only (never downloaded).
"""
import argparse
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from corpus.build import read_jsonl
from corpus.corpora import ROOT, path
from detector.features import direct_features
from detector.textutil import sha256

FEATS = os.path.join(ROOT, "results", "feats")
SLIM_KEYS = ("lp", "rank", "mu", "s2")


def slim(rec):
    """The per-token arrays features.window_features needs (no sampled log-probs, no ids)."""
    out = {"n": rec["n"], "offsets": rec["offsets"].astype(np.int32)}
    out["lp"] = {m: rec["lp"][m].astype(np.float32) for m in ("O", "P")}
    out["rank"] = {"O": rec["rank"]["O"].astype(np.int32)}
    out["mu"] = {k: rec["mu"][k].astype(np.float32) for k in ("OO", "PP", "OP")}
    out["s2"] = {k: rec["s2"][k].astype(np.float32) for k in ("OP", "PP")}
    if rec.get("lp_asst") is not None:
        out["lp_asst"] = rec["lp_asst"].astype(np.float32)
    return out


def _feats(args):
    rec, text = args
    return direct_features(rec, text)


def read_stream(p):
    """{id: record} of a .pkl.part stream (last record per id wins; a torn last record is ignored)."""
    out = {}
    if not os.path.exists(p):
        return out
    with open(p, "rb") as fh:
        while True:
            try:
                r = pickle.load(fh)
            except EOFError:
                break
            except Exception:  # a partially written last record
                break
            out[r["id"]] = r
    return out


def feature_path(corpus, key):
    return os.path.join(FEATS, f"{corpus}__{key}.pkl.part")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--observer", default="qwen3-0.6b")
    ap.add_argument("--performer", default="qwen3-1.7b")
    ap.add_argument("--scorer-batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    from detector.scorer import PairScorer
    sc = PairScorer(os.path.join(ROOT, "models", args.observer), os.path.join(ROOT, "models", args.performer),
                    batch_size=args.scorer_batch)
    key = sc.config_key()
    os.makedirs(FEATS, exist_ok=True)
    pool = ProcessPoolExecutor(args.workers)
    for corpus in args.corpora.split(","):
        out = feature_path(corpus, key)
        with open(out[:-len(".pkl.part")] + ".meta.json", "w") as fh:
            json.dump({**sc.config(), "config_key": key}, fh, indent=1)
        done = {i: r["sha256"] for i, r in read_stream(out).items()}
        rows = [r for r in read_jsonl(path(corpus))]
        todo = [r for r in rows if done.get(r["id"]) != sha256(r["text"])][:args.limit]
        print(f"{corpus}: {len(rows)} rows, {len(rows) - len(todo)} done, {len(todo)} to extract", flush=True)
        t0 = time.time()
        with open(out, "ab") as fh:
            pending = None
            for b0 in range(0, len(todo), args.batch):
                batch = todo[b0:b0 + args.batch]
                texts = [r["text"] for r in batch]
                recs = sc.score(texts)
                fut = pool.map(_feats, list(zip(recs, texts)), chunksize=4)
                if pending is not None:
                    _write(fh, *pending)
                pending = (batch, recs, fut)
                if (b0 // args.batch) % 20 == 0:
                    rate = (b0 + len(batch)) / max(time.time() - t0, 1e-6)
                    print(f"  {corpus} {b0 + len(batch)}/{len(todo)} ({rate:.1f} rows/s)", flush=True)
            if pending is not None:
                _write(fh, *pending)
        print(f"{corpus}: done in {time.time() - t0:.0f}s", flush=True)
    pool.shutdown()


def _write(fh, batch, recs, fut):
    for r, rec, f in zip(batch, recs, fut):
        pickle.dump({"id": r["id"], "sha256": sha256(r["text"]), "feats": f, "hid": rec["hid"], "slim": slim(rec)},
                    fh, protocol=pickle.HIGHEST_PROTOCOL)
    fh.flush()


if __name__ == "__main__":
    main()

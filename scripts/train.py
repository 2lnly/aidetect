"""Train the stacked detector (REBUILD.md §7, decisions 001-003).

  .venv/bin/python -I scripts/train.py --model B --run-tag r1      (model A: no 2025-26 frontier training rows)

Steps: rows of every corpus minus the audit's exclusions -> features (abort on any missing or stale row) -> CV
families and folds (assigned once over model B's training families, data/processed/folds.json) -> training weights
-> stack fit with family CV and OOF meta scores -> sentence window model -> Platt calibration, thresholds
(all training humans, student writing, school essays) and the school_essay profile -> evaluation of the three views
(OOF, in-distribution test, held-out test) -> bundle (results/bundle_<model>_<tag>/) and report
(results/reports/<model>_<tag>.json, OOF and test scores in results/reports/scores_<model>_<tag>.csv).
"""
import argparse
import csv
import glob
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from corpus.build import read_jsonl
from corpus.corpora import ESSAY_SOURCES, ROOT, existing
from corpus.families import SEEDED_FROM_TRAIN, assign_folds, cv_family, heldout_family
from detector.features import window_features, windows
from detector.model import (ALL_FEATURES, FPRS, MODERN_SOURCES, StackedDetector, balanced_weights, save_bundle,
                            threshold_at_fpr)
from detector.textutil import sha256

AUDIT = os.path.join(ROOT, "data", "processed", "audit.json")
FEATS = os.path.join(ROOT, "results", "feats")
REPORTS = os.path.join(ROOT, "results", "reports")
MATCHED = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05)


def read_stream(p):
    import pickle
    out = {}
    with open(p, "rb") as fh:
        while True:
            try:
                r = pickle.load(fh)
            except Exception:  # EOF or a torn last record
                break
            out[r["id"]] = r
    return out


def load_features(key=None):
    """Features of one scorer configuration: `key`, or the only one present (decision 007 adds a second)."""
    metas = {}
    for m in glob.glob(os.path.join(FEATS, "*.meta.json")):
        metas.setdefault(json.load(open(m))["config_key"], m)
    if key is None:
        if len(metas) != 1:
            raise SystemExit(f"feature files from {len(metas)} scorer configurations {sorted(metas)}: pass --scorer-key")
        key = next(iter(metas))
    elif key not in metas:
        raise SystemExit(f"no feature files for scorer key {key} (have {sorted(metas)})")
    feats = {}
    for p in sorted(glob.glob(os.path.join(FEATS, f"*__{key}.pkl.part"))):
        feats.update(read_stream(p))
    cfg = json.load(open(metas[key]))
    return feats, cfg


def metrics(s, y, thr):
    s, y = np.asarray(s, float), np.asarray(y)
    h, a = s[y == 0], s[y == 1]
    out = {"n_human": int(len(h)), "n_ai": int(len(a))}
    if len(h) and len(a):
        out["auroc"] = float(roc_auc_score(y, s))
    for f, name in zip(FPRS, ("very_likely", "likely", "possibly")):
        t = thr[f]
        if len(h):
            out[f"fpr_{name}"] = float((h > t).mean())
            out[f"n_human_{name}"] = int((h > t).sum())
        if len(a):
            out[f"tpr_{name}"] = float((a > t).mean())
    if len(h) >= 100 and len(a):
        out["matched_fpr_tpr"] = {str(f): float((a > threshold_at_fpr(h, f)).mean()) for f in MATCHED}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["A", "B"], default="B")
    ap.add_argument("--run-tag", default="r1")
    ap.add_argument("--features", default="all", help="comma-separated groups or 'all'")
    ap.add_argument("--scorer-key", default=None, help="feature files of this scorer configuration (decision 007)")
    ap.add_argument("--smoke", action="store_true", help="code check on whatever corpora exist: folds are not saved, "
                    "outputs go to results/smoke/, no metric is printed")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)  # noqa: E731
    audit = json.load(open(AUDIT)) if os.path.exists(AUDIT) else {"exclude": [], "cv_merges": {}}
    excl, merges = set(audit["exclude"]), audit.get("cv_merges", {})
    rows = [r for p in existing() for r in read_jsonl(p) if r["id"] not in excl]
    feats, cfg = load_features(args.scorer_key)
    missing = [r["id"] for r in rows if r["id"] not in feats or feats[r["id"]]["sha256"] != sha256(r["text"])]
    if missing:
        raise SystemExit(f"{len(missing)} rows without (current) features, e.g. {missing[:5]}: extract first")
    log(f"{len(rows)} rows ({len(excl)} excluded by the audit); features for all")
    train_all = [r for r in rows if r["split"] == "train" and r["label"] in (0, 1)]
    if args.smoke:
        fams = sorted(set(cv_family(r, merges) for r in train_all))
        folds_map = {f: i % 5 for i, f in enumerate(fams)}
    else:
        folds_map = assign_folds([cv_family(r, merges) for r in train_all])
    tr = [r for r in train_all if not (args.model == "A" and r["source"] == "frontier")]
    te = [r for r in rows if r["split"] == "test" and r["label"] in (0, 1)]
    mx = [r for r in rows if r["split"] == "mixed"]
    fam = [cv_family(r, merges) for r in tr]
    folds = np.array([folds_map[f] for f in fam])
    y = np.array([r["label"] for r in tr])
    src = np.array([r["source"] for r in tr])
    w = balanced_weights(y, fam)
    groups = ALL_FEATURES if args.features == "all" else set(args.features.split(","))
    names = sorted(n for n in feats[tr[0]["id"]]["feats"] if n.split(".")[0] in groups)
    keys = sorted(feats[tr[0]["id"]]["hid"])

    def mats(rs):
        X = {n: np.array([feats[r["id"]]["feats"].get(n, 0.0) for r in rs], dtype=float) for n in names}
        H = {k: np.stack([feats[r["id"]]["hid"][k] for r in rs]).astype(np.float32) for k in keys}
        return X, H, [r["text"] for r in rs]

    X, H, texts = mats(tr)
    log(f"model {args.model}: train {len(tr)} ({int((y == 0).sum())} human / {int((y == 1).sum())} AI), "
        f"test {len(te)}, mixed {len(mx)}; {len(names)} direct features, {len(keys)} probe keys, "
        f"{len(set(fam))} CV families in {len(set(folds))} folds")
    det = StackedDetector(names, keys)
    oof, _ = det.fit(X, texts, H, y, w, np.isin(src, MODERN_SOURCES), folds, groups, log=log)
    # sentence window model on every training chunk's windows
    Xw, yw, ww = [], [], []
    for r, yi, wi in zip(tr, y, w):
        rec = feats[r["id"]]["slim"]
        wins, _ = windows(r["text"], rec)
        for _, _, ta, tb in wins:
            Xw.append(window_features(rec, ta, tb))
            yw.append(yi)
            ww.append(wi / len(wins))
    det.fit_windows(np.array(Xw), np.array(yw), np.array(ww))
    essays = (y == 0) & np.isin(src, list(ESSAY_SOURCES))
    det.set_calibration(oof, y, y == 0, w,
                        references={"student writing": (y == 0) & (src == "student_academic"), "school essays": essays},
                        profiles={"school_essay": {"school essays": essays}})
    det.scorer_config = {k: cfg[k] for k in ("observer", "performer", "device", "dtype", "max_tokens", "n_samples",
                                              "layers_O", "layers_P", "assistant")}
    det.name, det.trained = f"model {args.model} {args.run_tag}", time.strftime("%Y-%m-%d")
    if not args.smoke:
        log("thresholds", det.thresholds, det.threshold_source)
        log("school_essay profile", det.profile_thresholds, det.profile_source)
    # evaluation
    train_hfam = {heldout_family(r) for r in tr}

    def score(rs):
        if not rs:
            return np.zeros(0)
        Xe, He, te_texts = mats(rs)
        L1 = det.apply_l1(det.l1_models, te_texts, He, [n for n in det.feat_names if n not in Xe])
        return det.decision(Xe, L1)

    s_te, s_mx = score(te), score(mx)
    y_te = np.array([r["label"] for r in te])
    held = np.array([heldout_family(r) not in train_hfam and r["subset"] not in SEEDED_FROM_TRAIN for r in te])
    thr = det.thresholds
    rep = {"model": args.model, "run_tag": args.run_tag, "features": sorted(groups), "n_features": len(det.feat_names),
           "thresholds": {str(k): v for k, v in thr.items()},
           "threshold_source": {str(k): v for k, v in det.threshold_source.items()},
           "profile_thresholds": {p: {str(k): v for k, v in t.items()} for p, t in det.profile_thresholds.items()},
           "n_rounds": det.n_rounds, "fold_rounds": det.fold_rounds, "probe_C": det.probe_C,
           "views": {"oof": metrics(oof, y, thr), "in_distribution": metrics(s_te[~held], y_te[~held], thr),
                     "held_out": metrics(s_te[held], y_te[held], thr)},
           "n_train": len(tr), "n_test": len(te), "n_mixed": len(mx), "excluded_by_audit": len(excl)}
    by = defaultdict(list)
    for i, r in enumerate(te):
        by[(heldout_family(r), bool(held[i]))].append(i)
    rep["by_test_set"] = [{"test_set": f, "held_out": hd, **metrics(s_te[idx], y_te[idx], thr)}
                          for (f, hd), idx in sorted(by.items())]
    sub = defaultdict(list)
    for i, r in enumerate(tr):
        if r["label"] == 0:
            sub[(r["source"], r["subset"])].append(oof[i])
    rep["oof_human_subsets"] = sorted([{"source": a, "subset": b, "n": len(v),
                                        **{f"above_{n}": float((np.array(v) > thr[f]).mean())
                                           for f, n in zip(FPRS, ("very_likely", "likely", "possibly"))}}
                                       for (a, b), v in sub.items()], key=lambda d: -d["above_possibly"])
    rep["mixed"] = {"n": len(mx), **{f"flagged_{n}": float((s_mx > thr[f]).mean()) if len(mx) else None
                                     for f, n in zip(FPRS, ("very_likely", "likely", "possibly"))}}
    tag = f"{args.model}_{args.run_tag}"
    out_root = os.path.join(ROOT, "results", "smoke") if args.smoke else os.path.join(ROOT, "results")
    reports = os.path.join(out_root, "reports") if args.smoke else REPORTS
    fp = save_bundle(det, os.path.join(out_root, f"bundle_{tag}"), report=rep)
    rep["fingerprint"] = fp
    os.makedirs(reports, exist_ok=True)
    with open(os.path.join(reports, f"{tag}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    if args.smoke:
        log(f"smoke run finished: bundle {fp} in {out_root} (metrics not printed)")
        return
    with open(os.path.join(REPORTS, f"scores_{tag}.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "view", "label", "score", "cv_family", "heldout_family", "source", "subset"])
        for r, s, f in zip(tr, oof, fam):
            wr.writerow([r["id"], "oof", r["label"], f"{s:.5f}", f, heldout_family(r), r["source"], r["subset"]])
        for r, s, hd in zip(te, s_te, held):
            wr.writerow([r["id"], "held_out" if hd else "in_distribution", r["label"], f"{s:.5f}",
                         cv_family(r, merges), heldout_family(r), r["source"], r["subset"]])
        for r, s in zip(mx, s_mx):
            wr.writerow([r["id"], "mixed", r["label"], f"{s:.5f}", cv_family(r, merges), heldout_family(r),
                         r["source"], r["subset"]])
    v = rep["views"]
    log(f"bundle {fp}: OOF AUROC {v['oof'].get('auroc', 0):.4f}; in-dist {v['in_distribution'].get('auroc', 0):.4f}; "
        f"held-out {v['held_out'].get('auroc', 0):.4f}, likely {v['held_out'].get('tpr_likely', 0):.3f} at FPR "
        f"{v['held_out'].get('fpr_likely', 0):.4f}")
    print(json.dumps(Counter(src.tolist()).most_common(8)))


if __name__ == "__main__":
    main()

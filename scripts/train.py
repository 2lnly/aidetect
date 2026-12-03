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
    ap.add_argument("--augment", default="", help="attacks of data/processed/corpus_aug.jsonl to add (decision 010)")
    ap.add_argument("--aug-mode", choices=["score", "train"], default="score",
                    help="score: augmented rows only get OOF scores; train: they are training rows")
    ap.add_argument("--aug-weight", type=float, default=0.5, help="weight of an augmented row / its source row's")
    ap.add_argument("--enc", default=None, help="results/feats/enc_<tag>.json: the fine-tuned encoder's logits as the "
                    "stack input enc.logit (decision 011; OOF for training rows)")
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
    n0 = len(tr)  # original training rows come first; augmented rows (decision 010) follow
    fit_mask = np.ones(n0, bool)
    aug_attacks = [a for a in args.augment.split(",") if a]
    if aug_attacks:
        pos = {r["id"]: i for i, r in enumerate(tr)}
        aug = [r for r in read_jsonl(os.path.join(ROOT, "data", "processed", "corpus_aug.jsonl"))
               if r["meta"]["attack"] in aug_attacks and r["meta"]["aug_of"] in pos]
        miss = [r["id"] for r in aug if r["id"] not in feats or feats[r["id"]]["sha256"] != sha256(r["text"])]
        if miss:
            raise SystemExit(f"{len(miss)} augmented rows without (current) features, e.g. {miss[:3]}")
        si = np.array([pos[r["meta"]["aug_of"]] for r in aug], dtype=int)
        assert all(r["label"] == tr[i]["label"] for r, i in zip(aug, si))
        tr = tr + aug
        fam = fam + [fam[i] for i in si]
        folds = np.concatenate([folds, folds[si]])
        y = np.concatenate([y, y[si]])
        src = np.concatenate([src, src[si]])
        train_aug = args.aug_mode == "train"
        w = np.concatenate([w, w[si] * (args.aug_weight if train_aug else 0.0)])
        fit_mask = np.concatenate([fit_mask, np.full(len(aug), train_aug)])
        log(f"augmentation ({args.aug_mode}): {len(aug)} rows "
            f"{dict(Counter((r['meta']['attack'], r['label']) for r in aug))}")
    groups = ALL_FEATURES if args.features == "all" else set(args.features.split(","))
    names = sorted(n for n in feats[tr[0]["id"]]["feats"] if n.split(".")[0] in groups)
    enc = None
    if args.enc:
        enc = json.load(open(os.path.join(ROOT, "results", "feats", f"enc_{args.enc}.json")))
        need = [r["id"] for r in tr + te + mx if r["id"] not in enc]
        if need:
            raise SystemExit(f"{len(need)} rows without an encoder logit in enc_{args.enc}.json, e.g. {need[:3]}")
        names = names + ["enc.logit"]
    keys = sorted(feats[tr[0]["id"]]["hid"])

    def mats(rs):
        X = {n: np.array([feats[r["id"]]["feats"].get(n, 0.0) for r in rs], dtype=float) for n in names
             if n != "enc.logit"}
        if enc is not None:
            X["enc.logit"] = np.array([enc[r["id"]] for r in rs], dtype=float)
        H = {k: np.stack([feats[r["id"]]["hid"][k] for r in rs]).astype(np.float32) for k in keys}
        return X, H, [r["text"] for r in rs]

    X, H, texts = mats(tr)
    log(f"model {args.model}: train {len(tr)} ({int((y == 0).sum())} human / {int((y == 1).sum())} AI), "
        f"test {len(te)}, mixed {len(mx)}; {len(names)} direct features, {len(keys)} probe keys, "
        f"{len(set(fam))} CV families in {len(set(folds))} folds")
    det = StackedDetector(names, keys)
    oof, _ = det.fit(X, texts, H, y, w, np.isin(src, MODERN_SOURCES), folds, groups, log=log, fit_mask=fit_mask)
    # sentence window model on every training chunk's windows
    Xw, yw, ww = [], [], []
    for r, yi, wi in zip(tr[:n0], y[:n0], w[:n0]):  # original rows only
        rec = feats[r["id"]]["slim"]
        wins, _ = windows(r["text"], rec)
        for _, _, ta, tb in wins:
            Xw.append(window_features(rec, ta, tb))
            yw.append(yi)
            ww.append(wi / len(wins))
    det.fit_windows(np.array(Xw), np.array(yw), np.array(ww))
    fm = fit_mask  # calibration and thresholds on the fitted rows (augmented humans count as humans when trained)
    essays = ((y == 0) & np.isin(src, list(ESSAY_SOURCES)))[fm]
    det.set_calibration(oof[fm], y[fm], (y == 0)[fm], w[fm],
                        references={"student writing": ((y == 0) & (src == "student_academic"))[fm],
                                    "school essays": essays},
                        profiles={"school_essay": {"school essays": essays}})
    det.scorer_config = {k: cfg[k] for k in ("observer", "performer", "device", "dtype", "max_tokens", "n_samples",
                                              "layers_O", "layers_P", "assistant")}
    det.name, det.trained = f"model {args.model} {args.run_tag}", time.strftime("%Y-%m-%d")
    if args.enc:
        det.encoder_path = os.path.join(ROOT, "results", "encoders", args.enc)  # copied into bundle/ when shipped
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
           "views": {"oof": metrics(oof[:n0], y[:n0], thr),
                     "in_distribution": metrics(s_te[~held], y_te[~held], thr),
                     "held_out": metrics(s_te[held], y_te[held], thr)},
           "n_train": n0, "n_aug": len(tr) - n0, "n_test": len(te), "n_mixed": len(mx), "excluded_by_audit": len(excl)}
    by = defaultdict(list)
    for i, r in enumerate(te):
        by[(heldout_family(r), bool(held[i]))].append(i)
    rep["by_test_set"] = [{"test_set": f, "held_out": hd, **metrics(s_te[idx], y_te[idx], thr)}
                          for (f, hd), idx in sorted(by.items())]
    sub = defaultdict(list)
    for i, r in enumerate(tr[:n0]):
        if r["label"] == 0:
            sub[(r["source"], r["subset"])].append(oof[i])
    rep["oof_human_subsets"] = sorted([{"source": a, "subset": b, "n": len(v),
                                        **{f"above_{n}": float((np.array(v) > thr[f]).mean())
                                           for f, n in zip(FPRS, ("very_likely", "likely", "possibly"))}}
                                       for (a, b), v in sub.items()], key=lambda d: -d["above_possibly"])
    if aug_attacks:
        rep["augmentation"] = {"attacks": aug_attacks, "mode": args.aug_mode, "weight": args.aug_weight}
        oh = oof[:n0][y[:n0] == 0]
        rep["oof_aug"] = {}
        for a in aug_attacks:
            idx = np.array([i for i in range(n0, len(tr)) if tr[i]["meta"]["attack"] == a], dtype=int)
            ya, sa = y[idx], oof[idx]
            d = {"n_ai": int((ya == 1).sum()), "n_human": int((ya == 0).sum())}
            for f, nm in zip(FPRS, ("very_likely", "likely", "possibly")):
                d[f"tpr_{nm}"] = float((sa[ya == 1] > thr[f]).mean()) if (ya == 1).any() else None
                d[f"fpr_{nm}"] = float((sa[ya == 0] > thr[f]).mean()) if (ya == 0).any() else None
            if (ya == 1).any():
                d["auroc_vs_original_humans"] = float(roc_auc_score(
                    np.r_[np.zeros(len(oh)), np.ones(int((ya == 1).sum()))], np.r_[oh, sa[ya == 1]]))
            rep["oof_aug"][a] = d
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
        for i, (r, s, f) in enumerate(zip(tr, oof, fam)):
            view = "oof" if i < n0 else f"oof_aug:{r['meta']['attack']}"
            wr.writerow([r["id"], view, r["label"], f"{s:.5f}", f, heldout_family(r), r["source"], r["subset"]])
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

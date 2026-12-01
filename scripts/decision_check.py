"""The OOF adoption criteria of a decision file, computed from training reports (OOF view of model B only).

  .venv/bin/python -I scripts/decision_check.py --candidate B_L1 --baseline B_r3     (decision 007)

Prints and writes results/reports/decision_<candidate>_vs_<baseline>.json:
1. OOF AUROC >= baseline + 0.005;
2. OOF TPR at matched 1% FPR >= baseline + 3 points;
3. OOF 'very likely' TPR >= 5%;
4. no human subset (CV family, subset) with >= 50 OOF rows has more than 4% of its rows above the 'likely' threshold.
Scores in the CSV are rounded to 5 decimals, so thresholds are rounded alike (ties stay below, strict '>').
"""
import argparse
import csv
import json
import os
from collections import defaultdict

from corpus.corpora import ROOT

REPORTS = os.path.join(ROOT, "results", "reports")


def subsets_over_likely(tag, min_n=50):
    rep = json.load(open(os.path.join(REPORTS, f"{tag}.json")))
    t1 = round(rep["thresholds"]["0.01"], 5)
    g = defaultdict(list)
    with open(os.path.join(REPORTS, f"scores_{tag}.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["view"] == "oof" and r["label"] == "0":
                g[(r["cv_family"], r["subset"])].append(float(r["score"]) > t1)
    rows = sorted(((f"{f} | {s}", len(v), sum(v) / len(v)) for (f, s), v in g.items() if len(v) >= min_n),
                  key=lambda x: -x[2])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline", required=True)
    args = ap.parse_args()
    view = {t: json.load(open(os.path.join(REPORTS, f"{t}.json")))["views"]["oof"] for t in (args.candidate, args.baseline)}
    c, b = view[args.candidate], view[args.baseline]
    worst = subsets_over_likely(args.candidate)
    crit = [
        ("OOF AUROC >= baseline + 0.005", c["auroc"] >= b["auroc"] + 0.005, c["auroc"], b["auroc"]),
        ("OOF TPR at matched 1% FPR >= baseline + 0.03", c["matched_fpr_tpr"]["0.01"] >= b["matched_fpr_tpr"]["0.01"] + 0.03,
         c["matched_fpr_tpr"]["0.01"], b["matched_fpr_tpr"]["0.01"]),
        ("OOF 'very likely' TPR >= 0.05", c["tpr_very_likely"] >= 0.05, c["tpr_very_likely"], b["tpr_very_likely"]),
        ("no human subset (n >= 50) above 'likely' > 4%", worst[0][2] <= 0.04, worst[0], subsets_over_likely(args.baseline)[0]),
    ]
    out = {"candidate": args.candidate, "baseline": args.baseline,
           "criteria": [{"criterion": n, "met": bool(m), "candidate": cv, "baseline": bv} for n, m, cv, bv in crit],
           "adopt": all(m for _, m, _, _ in crit), "worst_subsets": worst[:5]}
    for r in out["criteria"]:
        print(f"{'MET ' if r['met'] else 'NOT '} {r['criterion']}: candidate {r['candidate']}, baseline {r['baseline']}")
    print("adopt" if out["adopt"] else "do not adopt")
    with open(os.path.join(REPORTS, f"decision_{args.candidate}_vs_{args.baseline}.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

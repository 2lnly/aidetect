"""The OOF adoption criteria of decisions 010 and 011 from two training reports.

  .venv/bin/python -I scripts/decision_check_robust.py --decision 010 --candidate B_V1 --baseline B_Z1
  .venv/bin/python -I scripts/decision_check_robust.py --decision 011 --candidate B_E1 --baseline B_V1

Both reports must carry the oof_aug views of typo3, synonym15 and para_qwen4b (train.py --augment). Writes
results/reports/decision<decision>_<candidate>_vs_<baseline>.json.
"""
import argparse
import json
import os

from corpus.corpora import ROOT

REPORTS = os.path.join(ROOT, "results", "reports")


def worst_subset(rep, min_n=50):
    rows = [r for r in rep["oof_human_subsets"] if r["n"] >= min_n]
    return max(rows, key=lambda r: r["above_likely"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision", choices=["010", "011"], required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline", required=True)
    args = ap.parse_args()
    c = json.load(open(os.path.join(REPORTS, f"{args.candidate}.json")))
    b = json.load(open(os.path.join(REPORTS, f"{args.baseline}.json")))
    co, bo = c["views"]["oof"], b["views"]["oof"]
    ca, ba = c["oof_aug"], b["oof_aug"]
    ws = worst_subset(c)
    crit = [("clean OOF AUROC >= baseline - 0.002", co["auroc"] >= bo["auroc"] - 0.002, co["auroc"], bo["auroc"])]
    if args.decision == "010":
        crit.append(("para_qwen4b AI 'likely' TPR >= baseline + 10 points",
                     ca["para_qwen4b"]["tpr_likely"] >= ba["para_qwen4b"]["tpr_likely"] + 0.10,
                     ca["para_qwen4b"]["tpr_likely"], ba["para_qwen4b"]["tpr_likely"]))
    else:
        crit.append(("gain: clean OOF AUROC >= baseline + 0.003 or para_qwen4b TPR >= baseline + 5 points",
                     co["auroc"] >= bo["auroc"] + 0.003 or
                     ca["para_qwen4b"]["tpr_likely"] >= ba["para_qwen4b"]["tpr_likely"] + 0.05,
                     (co["auroc"], ca["para_qwen4b"]["tpr_likely"]), (bo["auroc"], ba["para_qwen4b"]["tpr_likely"])))
    for a in ("typo3", "synonym15"):
        crit.append((f"{a} AI 'likely' TPR >= baseline - 1 point", ca[a]["tpr_likely"] >= ba[a]["tpr_likely"] - 0.01,
                     ca[a]["tpr_likely"], ba[a]["tpr_likely"]))
    crit.append(("original human 'likely' FPR <= 1.0%", co["fpr_likely"] <= 0.010, co["fpr_likely"], bo["fpr_likely"]))
    for a in ("typo3", "synonym15"):
        crit.append((f"{a} human 'likely' FPR <= 1.5%", ca[a]["fpr_likely"] <= 0.015, ca[a]["fpr_likely"],
                     ba[a]["fpr_likely"]))
    crit.append(("worst human subset (n >= 50) above 'likely' <= 4%", ws["above_likely"] <= 0.04,
                 (ws["source"], ws["subset"], ws["n"], ws["above_likely"]), None))
    crit.append(("OOF 'very likely' TPR >= 5%", co["tpr_very_likely"] >= 0.05, co["tpr_very_likely"],
                 bo["tpr_very_likely"]))
    out = {"decision": args.decision, "candidate": args.candidate, "baseline": args.baseline,
           "criteria": [{"criterion": n, "met": bool(m), "candidate": cv, "baseline": bv} for n, m, cv, bv in crit],
           "adopt": all(m for _, m, _, _ in crit)}
    for r in out["criteria"]:
        print(f"{'MET ' if r['met'] else 'NOT '} {r['criterion']}: candidate {r['candidate']}, baseline {r['baseline']}")
    print("adopt" if out["adopt"] else "do not adopt")
    with open(os.path.join(REPORTS, f"decision{args.decision}_{args.candidate}_vs_{args.baseline}.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)


if __name__ == "__main__":
    main()

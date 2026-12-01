"""Command line: python -m detector.cli [--explain] [--json] [--profile school_essay] FILE...

FILE may be .txt, .md, .pdf, .docx, or `-` for stdin. An unknown profile is an argparse error (exit 2).
"""
import argparse
import json
import os
import sys

from .api import DISCLAIMER, AIDetector
from .io import read_document

PROFILE_HELP = ("operating thresholds: 'default', or 'school_essay' for grade 6-12 and English-learner essays only "
                "(not for college, university or IB coursework)")


def _fmt(res, path, explain):
    lines = [f"== {path}"]
    if res["logit"] is None:
        lines.append(f"verdict: {res['verdict']} ({res['n_prose_words']} words of prose)")
        return "\n".join(lines)
    lines.append(f"verdict: {res['verdict']}")
    lines.append(f"AI-likeness (P(AI), equal prior): {res['prob_ai']:.3f}   logit {res['logit']:.3f}   "
                 f"human percentile {100 * res['human_percentile']:.1f}%")
    lines.append(f"profile: {res['profile']}   chunks: {len(res['chunks'])}, flagged "
                 f"{100 * res['frac_chunks_flagged']:.0f}%   prose words: {res['n_prose_words']}   "
                 f"model {res['model']['fingerprint']}")
    if res.get("reliability") != "ok":
        lines.append(f"note: {res['reliability']}")
    if res["evasion"].get("evasion_suspected"):
        lines.append(f"evasion characters found and normalised: {res['evasion']}")
    if explain and res["top_features"]:
        lines.append("features that moved the score most:")
        for f in res["top_features"]:
            lines.append(f"  {f['contribution']:+.3f}  {f['feature']} ({f['group']}) = {f['value']:.3g}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m detector.cli", description="AI-text detector. " + DISCLAIMER)
    ap.add_argument("files", nargs="+", help=".txt, .md, .pdf, .docx, or - for stdin")
    ap.add_argument("--bundle", default=os.environ.get("AIDETECTOR_BUNDLE", "bundle"))
    ap.add_argument("--profile", default=None, help=PROFILE_HELP)
    ap.add_argument("--explain", action="store_true", help="show the features that moved the score")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    ap.add_argument("--no-sentences", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    det = AIDetector(args.bundle, device=args.device)
    try:
        det.model.thresholds_for(args.profile)
    except ValueError as e:
        ap.error(str(e))
    print(f"profile: {args.profile or 'default'}", file=sys.stderr)
    out = []
    for path in args.files:
        res = det.analyze(read_document(path), sentences=not args.no_sentences, explain=args.explain,
                          profile=args.profile)
        res["file"] = path
        out.append(res)
        if not args.json:
            print(_fmt(res, path, args.explain))
    if args.json:
        print(json.dumps(out if len(out) > 1 else out[0], indent=1))
    else:
        print(DISCLAIMER)


if __name__ == "__main__":
    main()

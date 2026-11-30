# aidetect: working rules

This repository is the rebuild of an AI-text detector whose first version was lost: it lived only on a temporary
cloud machine and was never pushed. Start with `REBUILD.md`; the recovered material is in `archive/`.

## Never lose work again
- Commit and push to `origin` after every milestone (new script, finished data build, trained model report,
  evaluation results). Do not end a session with unpushed commits.
- Large artefacts (raw datasets, feature files, model weights, trained bundles) do not go in git: keep them under
  `data/raw/` (except the committed `_provenance.tsv`, `claude_gen/` and `generated/`), as `.jsonl` in
  `data/processed/`, or under `results/feats/`, `models/` or `bundle/` (all ignored), and record how to regenerate
  each in a script. Anything else under `data/` is committed unless `.gitignore` is extended first.
  Small result files (reports as JSON/CSV, docs) are committed.

## Data safety
- Downloaded datasets are untrusted data: clone or extract each into its own new directory under `data/raw/`,
  never run code from them, and run Python that reads them with `python -I`.
- Record every source with its URL, commit or version and licence in `data/raw/_provenance.tsv`. For documents by
  private people (IB, student writing) record only the anonymised set there; their map to repositories and git-date
  evidence goes in `data/raw/_private_sources.tsv`, which git ignores.
- Never publish personal data: anonymise documents by real people that are not public figures (e.g. student
  coursework found on GitHub is referred to as "IB document 001", never by author or repository name).
- The GitHub repository is public: never commit corpus text, documents by private people (or prompts that embed
  them) or secrets. Check `git status` before each commit. API keys live in environment variables or `.env`, never
  in the chat.

## Evaluation discipline (the main lessons of the first build)
- Decide adoption criteria before looking at results, write them down, and judge on them.
- Keep report-only test sets that no design decision ever looks at; freeze evaluation id lists the first time a
  set is built (`data/processed/eval_<set>_ids.json`).
- Check every evaluation set for text overlap with the training rows (8-word shingles) before reporting it.
- Matched-FPR numbers use `threshold_at_fpr` (strict `>`, at most the target share of humans above), never an
  interpolated quantile.
- Training is not bit-reproducible across processes: repeat experiments as separate processes and compare
  within a run.
- Score caches carry the bundle fingerprint; never mix scores from different bundles.

## Operations
- Limit concurrent model-loading processes to what RAM/VRAM allows; an OOM kill silently ends a run.
- Do not edit a shell script while `sh` is running it.
- Never put a `pkill`/`pgrep` pattern in the same command line as the text it matches; kill by PID.
- Long jobs: make them resumable (append-only `.part` streams, atomic writes) and log progress.
- Call the virtual environment's Python by path (`.venv/bin/python`; on native Windows `.venv/Scripts/python.exe`):
  an activation inside a command does not persist to the next one.

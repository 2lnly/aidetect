# 001: Parity criteria with the first build

Written 2026-12-01, before the first training run of M4 (no model of the rebuild has been trained, and no score of
any evaluation set exists). Copied from REBUILD.md §9 and adjusted only where the rebuild's data necessarily
differs; never edited after the first training run.

## Runs

- **Model B** (all training data) is trained twice, as two separate processes (`--run-tag r1`, `--run-tag r2`).
  Run r1 becomes `bundle/`. Every run is reported.
- **Model A** (no 2025-26 frontier training rows) is trained once (`r1`) to measure transfer to unseen vendors.
- Configuration: every feature group (`zs`, `sty`, `aux`, `lex`, `probe`, `mprobe`), the settings of decision 002,
  the corpus of decision 003 and the generated text of decision 004.

## Criteria

The rebuild reaches parity when **both** runs of model B meet all four:

1. **Held-out chunk AUROC ≥ 0.99** on the rebuild's held-out test rows (the nine held-out public families of
   decision 003 §2, the held-out frontier sources and HumanizerBench tools, the held-out Claude batches and the
   held-out red-team strategies). The composition differs from the first build's (its Claude batches are lost).
2. **No false 'likely', few false 'possibly'.** At the default thresholds, on every public human set (ASAP, PERSUADE,
   ELLIPSE and Kaggle humans; Liang, SlopBench, Russell and bench2026 humans), no document is flagged 'likely' and
   at most 0.5% are flagged 'possibly'. The same holds on the re-collected pre-ChatGPT IB documents and the textbook
   sections. The school_essay profile is reported, not judged.
3. **AUROC no more than 0.01 below the first build** on Kaggle (0.919), Russell (1.000), bench2026 (0.9996) and
   SlopBench (1.000).
4. **'Likely' detection** on the bench2026 and Russell AI texts no more than 10 points below the first build
   (89.4%, 73.3%).

## What follows the verdict

- **Parity is a verdict, not a design input.** A failure is recorded in `docs/RESULTS.md` with its numbers, and the
  work continues with REBUILD.md §10 in its fixed order.
- No change is chosen because of which report-only or held-out set failed. Any change gets a new decision file
  whose adoption criteria use OOF data only and are written before its results; it is never re-tuned on the
  report-only sets (REBUILD.md §8.2) or the held-out rows. If a report-only set is ever used to pick a change, the
  decision file says so and that set stops being called report-only.

# `detector/model.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Stacked detector model: thresholds, calibration, schema.
* Known: 37 lines; the file's length is not known.
* Line numbers are as printed in the transcript; the transcript shows no edit to this file.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Records used

* [459] `grep -n "def threshold_at_fpr" -A8 detector/model.py; grep -n "def pick_thresholds" -A30 detector/model.py`
* [summary] the session summary written at compaction (session_summary.md)

## Fragments, in file order

*Lines 1-101: missing.*

### Lines 102-138 (from [459])

````python
def threshold_at_fpr(human_scores, fpr):
    s = np.sort(np.asarray(human_scores))
    k = int(np.ceil((1 - fpr) * len(s))) - 1
    return float(s[min(max(k, 0), len(s) - 1)])


def pick_thresholds(s, human_mask, references, fprs):
    """For each target FPR, the highest threshold over all training humans and the reference sets (each with at
    least 100 texts): ({fpr: threshold}, {fpr: name of the set that set it})."""
    refs = {"all training humans": human_mask, **(references or {})}
    thr, src = {}, {}
    for f in fprs:
        cand = {name: threshold_at_fpr(s[m], f) for name, m in refs.items() if np.asarray(m).sum() >= 100}
        name = max(cand, key=cand.get)
        thr[f], src[f] = cand[name], name
    return thr, src


class Calibrated:
    """Platt scaling of the meta-model's log-odds: smooth and monotone. (Isotonic regression
    gave coarse probability steps on small training sets.) Decision thresholds are set
    separately from human score quantiles, so calibration only affects the displayed P(AI)."""

    def fit(self, s, y, w=None):
        self.lr = LogisticRegression(C=1e4, max_iter=1000).fit(np.asarray(s).reshape(-1, 1), y, sample_weight=w)
        return self

    def __call__(self, s):
        x = np.atleast_1d(np.asarray(s, dtype=float))
        if "iso" in self.__dict__:  # bundles pickled before the switch to Platt scaling
            return self.iso.predict(x)
        return self.lr.predict_proba(x.reshape(-1, 1))[:, 1]


SCHEMA_VERSION = 3  # bump when fitted attributes change meaning; AIDetector warns on a mismatch
# training sources of current (2025-26) chat-model text, for the modern probes
MODERN_SOURCES = ("claude_gen", "frontier", "redteam")
````

*Line 139 onwards: missing (length of the file unknown).*

### Position unknown: Method `thresholds_for` (a method of the model class; quoted in the session summary written at compaction, position in the file unknown; indentation shown as in the summary, relative to the class body) (from [summary])

````python
def thresholds_for(self, profile=None):
    """The operating thresholds: the default (every reference set; profile None, "" or "default") or a named profile's."""
    if not profile or profile == "default":
        return self.thresholds
    pt = getattr(self, "profile_thresholds", {})
    if profile not in pt:
        raise ValueError(f"unknown profile {profile!r}; this bundle has {sorted(pt) or 'none'}")
    return pt[profile]
````

## What the session summary says about this file

Quoted from the summary written when the conversation was compacted (a description of the file, not its code):

> - **detector/model.py:** `pick_thresholds`; `set_calibration(..., profiles=None)`; `thresholds_for`:
>   ```python
>   def thresholds_for(self, profile=None):
>       """The operating thresholds: the default (every reference set; profile None, "" or "default") or a named profile's."""
>       if not profile or profile == "default":
>           return self.thresholds
>       pt = getattr(self, "profile_thresholds", {})
>       if profile not in pt:
>           raise ValueError(f"unknown profile {profile!r}; this bundle has {sorted(pt) or 'none'}")
>       return pt[profile]
>   ```

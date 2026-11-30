# `scripts/build_essays.py`: recovered fragments (INCOMPLETE FILE)

Recovered from the transcript of the lost `/home/user/ai-detector` project (records from 2026-10-28 12:47 UTC on). **Only the parts below appear in the transcript; the rest of this file is missing** and has not been filled in. Do not use this as the whole file.

* Purpose (as stated in the transcript): Builds data/processed/corpus_essays.jsonl from the school-essay datasets.
* Known: 125 lines; the file's length is not known.
* Line numbers are those of the latest state the transcript shows (after every edit listed below). A fragment printed before an edit has been renumbered and has that edit applied.
* Code inside the fences is verbatim from the transcript's tool output (no line-number prefixes). `[N]` is the transcript record index (the `===== [N]` headers of transcript_dump.txt).

## Edits applied, in order

* [450] Edit in main(): the essay-corpus filter indexes only the corpora listed before corpus_essays.jsonl in final_train.CORPORA (3 comment/code lines added at 176-178), so lines after it move down by 3.

## Records used

* [56] `grep -n "^def shingles" -A6 scripts/build_essays.py`
* [424] `cat scripts/final_run.sh | head -40; grep -n "add_argument" scripts/run_baselines.py; grep -n "CORPORA\|def main\|dry" scripts/build_essays.py`
* [428] `sed -n 160,200p scripts/build_essays.py; grep -n "ESSAYS_OUT\|OUT =" scripts/build_essays.py; grep -n "^CORPORA" -A12 scripts/final_train.py`
* [433] `grep -n "(c)\|(a)\|(b)" scripts/build_essays.py | head; sed -n 255,325p scripts/build_essays.py`
* [450] Edit tool call on scripts/build_essays.py

## Fragments, in file order

*Lines 1-3: missing.*

### Line 4 (from [424])

````python
  python -I scripts/build_essays.py [--dry-run]
````

*Lines 5-41: missing.*

### Line 42 (from [424])

````python
from final_train import CORPORA  # noqa: E402
````

*Lines 43-44: missing.*

### Line 45 (from [428])

````python
OUT = os.environ.get("ESSAYS_OUT", f"{ROOT}/data/processed/corpus_essays.jsonl")
````

*Lines 46-111: missing.*

### Lines 112-118 (from [56])

````python
def shingles(text, n=8):
    w = re.findall(r"\w+", text.lower())
    return {zlib.crc32(" ".join(w[i:i + n]).encode()) for i in range(max(0, len(w) - n + 1))}


class Index:
    """crc32 8-word shingle -> row keys; a text 'hits' a key when they share >= 5 shingles."""
````

*Lines 119-159: missing.*

### Lines 160-203 (from [424], [428], [450])

````python
        return f"outfox:{m['essay_id']}"
    if ds == GEDE:
        return f"gede:{m['question_id']}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{ROOT}/models/qwen3-0.6b")

    # existing rows: shingle index over every corpus (a PERSUADE essay may sit in any essay dataset's rows)
    existing, ex_split = Index(), {}
    own = {os.path.abspath(OUT), os.path.abspath(f"{ROOT}/data/processed/corpus_essays.jsonl")}
    # only the corpora that existed when corpus_essays.jsonl was built: those listed before it in CORPORA (filtering
    # against the later round-13 corpora too would drop rows the shipped file has, and their features with them)
    pos = [os.path.abspath(cf) for cf in CORPORA].index(os.path.abspath(f"{ROOT}/data/processed/corpus_essays.jsonl"))
    others = [cf for cf in CORPORA[:pos] if os.path.abspath(cf) not in own]
    for cf in others:
        for line in open(cf):
            r = json.loads(line)
            if r["source"] in SOURCES or r["source"] in ("chatgpt-student-essay-study", "ghostbuster-data",
                                                         "ChatGPT-Detector-Bias", "ArguGPT"):
                existing.add(r["id"], shingles(r["text"]))
                ex_split[r["id"]] = r["split"]
    print(f"indexed {len(ex_split)} existing essay rows", flush=True)

    # pass 1: clean every candidate; for grouped datasets find the groups (OUTFOX essay ids, GEDE questions) that
    # existing rows already use, per split ('mixed' rows count as test)
    cands, used_groups = [], defaultdict(set)
    for ds, r in candidates():
        text, n_tok = fill_placeholders(r["text"], h(r["text"][:200]))
        text = clean(text, ds)
        if len(text.split()) < MIN_WORDS:
            continue
        g = group_of(ds, r)
        in_corpus = None  # decided in pass 2 for ungrouped datasets
        if g:
            hit = existing.hits(shingles(text))
            for k in hit:
                used_groups[g].add("test" if ex_split[k] == "mixed" else ex_split[k])
            in_corpus = bool(hit)
````

*Lines 204-257: missing.*

### Lines 258-328 (from [424], [433])

````python
                continue
            ch = chunks[random.Random(h(rid)).randrange(len(chunks))][1] if len(chunks) > 1 else chunks[0][1]
            if len(ch.split()) < MIN_WORDS:
                ch = chunks[0][1]
                if len(ch.split()) < MIN_WORDS:
                    continue
            taken[key] += 1
            new_idx.add(rid, sh)
            m = {k: v for k, v in meta.items() if k != "kind"}
            m.update(essay_group=g, placeholders_replaced=n_tok, kind=kind or None)
            rows.append(dict(id=rid, text=ch, full_words=len(text.split()), n_chunks=len(chunks),
                             label={"human": 0, "ai": 1}[label], split=split, source=ds, group=ds,
                             domain=domain, generator=gen, subset=subset, variant=meta.get("variant"), meta=m))
    # Post-selection filters. They run after the quotas, so every row that survives keeps the id (and the extracted
    # features) it had before the filters were added.
    # (a) OUTFOX essays of the splice evaluation set (make_splices.py: evaluation only) never train
    splice = {f"outfox:{json.loads(l)['id'].removeprefix('splice:')}" for l in open(f"{ROOT}/data/processed/splice_eval.jsonl")}
    for r in rows:
        if r["source"] == OUTFOX and r["split"] == "train" and r["meta"].get("essay_group") in splice:
            r["split"] = "test"
            r["meta"]["moved_to_test"] = "OUTFOX essay used by the splice evaluation set (splice_eval.jsonl)"
    # (b) no new GEDE test row from a question that already has training rows: its DIPPER paraphrases, rewrites and
    #     summaries derive from training texts in ways 8-gram overlap cannot see
    rows = [r for r in rows if not (r["source"] == GEDE and r["split"] == "test"
                                    and "train" in used_groups.get(r["meta"].get("essay_group"), set()))]
    # (c) no new row that shares text with a row of ANY existing corpus (the selection index covered the essay
    #     sources only; truth-mirror's HART essays and Claude's polished copies of human essays hold PERSUADE essays)
    keep = {r["id"] for r in rows}
    for cf in others:
        for line in open(cf):
            x = json.loads(line)
            if x["source"] in SOURCES:
                continue  # already in the selection index
            for rid in new_idx.hits(shingles(x["text"])):
                keep.discard(rid)
    dropped = len(rows) - len(keep)
    rows = [r for r in rows if r["id"] in keep]
    print(f"post-selection filters: {dropped} rows share text with another corpus", flush=True)
    # GEDE's comparison set (dataset/mixed_dataset_ids.txt: the items GPTZero, Ghostbuster, Fast-DetectGPT etc. were
    # run on) must stay usable for a same-item comparison: no new training row may come from one of its questions
    # unless an existing corpus already trains on that question
    gp = os.path.join(ROOT, "data/raw", GEDE)
    qid = {str(a["id"]): f"gede:{a['dataset']}:{a['question_id']}"
           for a in (json.loads(l) for l in gzip.open(f"{gp}/database/gede_answers.jsonl.gz", "rt"))}
    comparison = {qid[x.strip()] for x in open(f"{gp}/dataset/mixed_dataset_ids.txt") if x.strip()}
    for r in rows:
        g = r["meta"].get("essay_group")
        if r["source"] == GEDE and r["split"] == "train" and g in comparison and "train" not in used_groups.get(g, set()):
            r["split"] = "test"
            r["meta"]["moved_to_test"] = "question group of the GEDE comparison set (dataset/mixed_dataset_ids.txt)"
    c = Counter((r["split"], r["source"], r["label"], (r["meta"] or {}).get("variant") if r["label"] else "")
                for r in rows)
    for k, v in sorted(c.items(), key=str):
        print(k, v)
    print("total", len(rows), dict(Counter((r["split"], r["label"]) for r in rows)))
    # a group must not straddle splits
    gs = defaultdict(set)
    for r in rows:
        if r["meta"].get("essay_group"):
            gs[r["meta"]["essay_group"]].add(r["split"])
    bad = [g for g, s in gs.items() if (len(s) > 1 and not any(r["meta"].get("moved_to_test") for r in rows
                                                               if r["meta"].get("essay_group") == g))
           or (s & {"train"} and "test" in used_groups.get(g, set()))
           or (g.startswith("gede:") and "test" in s and "train" in used_groups.get(g, set()))]
    assert not bad, bad[:10]
    if not args.dry_run:
        random.Random(1234).shuffle(rows)
        with open(OUT + ".tmp", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, default=str) + "\n")
        os.replace(OUT + ".tmp", OUT)
````

*Line 329 onwards: missing (length of the file unknown).*

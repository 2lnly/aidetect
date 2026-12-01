"""Independent recomputation of C1-C5 (contamination, test/train overlap, held-out view, splitting units, copies).
Outputs ids/counts only to results/audit/verify/contam.json."""
import sys, json, csv, os
from collections import defaultdict, Counter
sys.path.insert(0, '/home/xiaohe/dstuff/aidetect')
from detector.textutil import shingles
from corpus.evalsets import load_set
from corpus.build import read_jsonl
from corpus.corpora import CORPORA, path
from sklearn.metrics import roc_auc_score

ROOT = '/home/xiaohe/dstuff/aidetect'
OUT = os.path.join(ROOT, 'results/audit/verify')
FP = 'fe7f223ad4b900ac'
SETS = ['asap_claude', 'asap_human', 'bench2026', 'bias', 'ellipse', 'famous', 'fewshot', 'fullia', 'gedecmp',
        'humdet', 'ib', 'kaggle', 'mixed', 'own', 'persuade', 'slop', 'splice', 'textbook']
LIKELY = {'likely AI-generated', 'very likely AI-generated'}

excl = set(json.load(open(os.path.join(ROOT, 'data/processed/audit_B_r1.json')))['exclude'])
rows = []
n_all = 0
for c in CORPORA:
    for r in read_jsonl(path(c)):
        n_all += 1
        if r['id'] in excl:
            continue
        r['_corpus'] = c
        rows.append(r)
print('rows', n_all, 'after exclusion', len(rows))
train = [r for r in rows if r['split'] == 'train']
test = [r for r in rows if r['split'] == 'test']
print('train', len(train), 'test', len(test), 'mixed', sum(r['split'] == 'mixed' for r in rows))

# training index
post = defaultdict(list)
tsize = []
for j, r in enumerate(train):
    sh = shingles(r['text'])
    tsize.append(len(sh))
    for x in sh:
        post[x].append(j)


def contam(text):
    sh = shingles(text)
    c = Counter()
    union = 0
    for x in sh:
        p = post.get(x)
        if p:
            union += 1
            for j in p:
                c[j] += 1
    n = max(len(sh), 1)
    mx = max(c.values(), default=0)
    best_row_share = max((v / n for v in c.values()), default=0.0)
    # share of the training row's own shingles (for copies)
    return {'n_sh': len(sh), 'max_shared': mx, 'ge3': sum(v >= 3 for v in c.values()),
            'ge10': sum(v >= 10 for v in c.values()), 'union_share': union / n,
            'max_row_share': best_row_share, 'rows': c}


def auroc(pairs):
    ys = [y for y, s in pairs]
    if len(set(ys)) < 2:
        return None
    return roc_auc_score(ys, [s for y, s in pairs])


res = {}
docmax = {}
evaldocs = {}
mism = Counter()
mism_examples = defaultdict(list)
for s in SETS:
    de = json.load(open(os.path.join(ROOT, f'results/docs_eval/{s}__{FP}.json')))
    assert de['fingerprint'] == FP
    per = {}
    for i, text, meta in load_set(s):
        evaldocs[(s, i)] = text
        c = contam(text)
        cached = de['docs'][i]['contamination']
        for k_c, k_m in (('max_shared', 'max_shared'), ('rows_ge3', 'ge3'), ('rows_ge10', 'ge10')):
            if cached[k_c] != c[k_m]:
                mism[(s, k_c)] += 1
                mism_examples[s].append(i)
        if abs(cached['share_in_training'] - c['union_share']) > 1e-9:
            mism[(s, 'share_union')] += 1
        per[i] = {k: v for k, v in c.items() if k != 'rows'}
        docmax[(s, i)] = c['max_shared']
    docs = de['docs']
    n = len(per)
    ge3 = sum(p['max_shared'] >= 3 for p in per.values())
    ge10 = sum(p['max_shared'] >= 10 for p in per.values())
    ge30_union = sum(p['union_share'] >= 0.3 for p in per.values())
    ge30_row = sum(p['max_row_share'] >= 0.3 for p in per.values())
    largest_union = max(p['union_share'] for p in per.values())
    largest_row = max(p['max_row_share'] for p in per.values())
    out = {'docs': n, 'ge3': ge3, 'ge10': ge10, 'ge30pct_union': ge30_union, 'ge30pct_one_row': ge30_row,
           'largest_union_share': round(largest_union, 3), 'largest_one_row_share': round(largest_row, 3)}
    for view in ('all', 'clean'):
        keep = [i for i in per if view == 'all' or per[i]['max_shared'] < 3]
        sc = [(docs[i]['label'], docs[i]['logit']) for i in keep if docs[i]['logit'] is not None]
        a = auroc([(y, l) for y, l in sc if y in (0, 1)])
        out[f'auroc_{view}'] = None if a is None else round(a, 4)
        for lab, name in ((0, 'human'), (1, 'ai')):
            sel = [i for i in keep if docs[i]['label'] == lab and docs[i]['logit'] is not None]
            k = sum(docs[i]['verdict_default'] in LIKELY for i in sel)
            out[f'{name}_likely_{view}'] = [k, len(sel), None if not sel else round(100 * k / len(sel), 1)]
        # also abstentions per view
        out[f'abstained_{view}'] = sum(docs[i]['logit'] is None for i in keep)
    # mixed docs contamination too
    out['labels'] = dict(Counter(docs[i]['label'] for i in per))
    out['ge3_by_label'] = dict(Counter(docs[i]['label'] for i in per if per[i]['max_shared'] >= 3))
    res[s] = out
    print(s, out)
print('cache mismatches', dict(mism))

# C2: test rows vs training rows
c2 = {'n_test': len(test), 'ge3': 0, 'ge10': 0, 'ge20pct_one_row': 0, 'max_shared_max': 0}
test_ge3 = set()
test_contam = {}
for r in test:
    c = contam(r['text'])
    test_contam[r['id']] = (c['max_shared'], c['max_row_share'])
    if c['max_shared'] >= 3:
        c2['ge3'] += 1
        test_ge3.add(r['id'])
    if c['max_shared'] >= 10:
        c2['ge10'] += 1
    if c['max_row_share'] >= 0.2:
        c2['ge20pct_one_row'] += 1
    c2['max_shared_max'] = max(c2['max_shared_max'], c['max_shared'])
c2['ge3_by_source'] = dict(Counter(next(x['source'] for x in [r]) for r in test if r['id'] in test_ge3))
# also mixed rows vs train
mixed = [r for r in rows if r['split'] == 'mixed']
mx_ge3 = [r['id'] for r in mixed if contam(r['text'])['max_shared'] >= 3]
c2['mixed_rows'] = len(mixed)
c2['mixed_ge3'] = len(mx_ge3)
print('C2', c2)

# C3: held-out view with/without ge3 test rows
rep = json.load(open(os.path.join(ROOT, 'results/reports/B_r1.json')))
thr = round(rep['thresholds']['0.01'], 5)
sc = [r for r in csv.DictReader(open(os.path.join(ROOT, 'results/reports/scores_B_r1.csv'))) if r['view'] == 'held_out']


def view_stats(rs):
    ys = [int(r['label']) for r in rs]
    ss = [float(r['score']) for r in rs]
    hum = [s for y, s in zip(ys, ss) if y == 0]
    ai = [s for y, s in zip(ys, ss) if y == 1]
    return {'n': len(rs), 'auroc': round(roc_auc_score(ys, ss), 4),
            'tpr': [sum(s > thr for s in ai), len(ai), round(100 * sum(s > thr for s in ai) / len(ai), 1)],
            'fpr': [sum(s > thr for s in hum), len(hum), round(100 * sum(s > thr for s in hum) / len(hum), 1)]}


test_ids = {r['id'] for r in test}
c3 = {'threshold_likely_rounded': thr,
      'held_out_all': view_stats(sc),
      'held_out_without_ge3': view_stats([r for r in sc if r['id'] not in test_ge3]),
      'held_out_ids_not_test_rows': sum(r['id'] not in test_ids for r in sc),
      'held_out_ge3_rows': sum(r['id'] in test_ge3 for r in sc)}
ind = [r for r in csv.DictReader(open(os.path.join(ROOT, 'results/reports/scores_B_r1.csv'))) if r['view'] == 'in_distribution']
c3['in_distribution_all'] = view_stats(ind)
c3['in_distribution_without_ge3'] = view_stats([r for r in ind if r['id'] not in test_ge3])
c3['in_distribution_ge3_rows'] = sum(r['id'] in test_ge3 for r in ind)
print('C3', c3)

# C4: splitting units
def unit(r):
    m = r.get('meta', {})
    if m.get('essay_group'):
        return ('essay_group', m['essay_group'])
    if r['group'] != m.get('family'):
        return ('group', r['group'])
    doc = m.get('extra_chunk_of') or (r['id'] if r['source'] in ('claude_gen', 'redteam', 'student_academic') else None)
    if doc is None:
        doc = m.get('doc_id', r['id'])
    return ('doc', r['source'], doc)


us = defaultdict(set)
for r in rows:
    if r['split'] in ('train', 'test'):
        us[unit(r)].add(r['split'])
both = [u for u, v in us.items() if len(v) == 2]
# alternative: group field alone (no per-document split) to show which families are split per document
gs = defaultdict(set)
for r in rows:
    if r['split'] in ('train', 'test'):
        gs[r['group']].add(r['split'])
c4 = {'units': len(us), 'units_both': len(both), 'examples': [list(u) for u in both[:10]],
      'groups_both_by_group_field': sum(len(v) == 2 for v in gs.values())}
# doc_id collisions across families? same doc_id within same source in both splits
print('C4', c4)

# C5: training rows copying an eval document (>= 50% of the row's shingles in one doc)
epost = defaultdict(list)
ekeys = list(evaldocs)
for k, key in enumerate(ekeys):
    for x in shingles(evaldocs[key]):
        epost[x].append(k)
copies = []
for r in train:
    sh = shingles(r['text'])
    if not sh:
        continue
    c = Counter()
    for x in sh:
        for k in epost.get(x, ()):
            c[k] += 1
    if not c:
        continue
    k, v = max(c.items(), key=lambda kv: kv[1])
    if v / len(sh) >= 0.5:
        # all sets this row copies at >= 50%
        sets_hit = sorted({ekeys[kk][0] for kk, vv in c.items() if vv / len(sh) >= 0.5})
        best = ekeys[k]
        tgt = best[1] if best[0] == 'ib' else best[0]
        copies.append({'id': r['id'], 'source': r['source'], 'subset': r['subset'], 'label': r['label'],
                       'target': tgt, 'share': round(v / len(sh), 3), 'sets_hit': sets_hit})
c5 = {'n_eval_docs': len(ekeys), 'n_copies': len(copies),
      'by': Counter(f"{c['source']} | {c['subset']} | label {c['label']} -> {c['target']}" for c in copies).most_common(),
      'multi_set': [c for c in copies if len(c['sets_hit']) > 1]}
print('C5', c5['n_copies'])
for k, v in c5['by']:
    print('  ', k, v)

json.dump({'C1': res, 'C1_cache_mismatch': {f'{a}|{b}': v for (a, b), v in mism.items()},
           'C2': c2, 'C3': c3, 'C4': c4, 'C5': c5, 'copies': copies,
           'test_ge3': sorted(test_ge3), 'n_rows_after_excl': len(rows)},
          open(os.path.join(OUT, 'contam.json'), 'w'), indent=1, default=list)
# per-doc contamination for later scripts
json.dump({f'{s}|{i}': v for (s, i), v in docmax.items()}, open(os.path.join(OUT, 'doc_maxshared.json'), 'w'))

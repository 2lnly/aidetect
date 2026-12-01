import sys, json
from collections import defaultdict, Counter
sys.path.insert(0, '/home/xiaohe/dstuff/aidetect')
from corpus.build import read_jsonl
from corpus.corpora import CORPORA, path
excl = set(json.load(open('/home/xiaohe/dstuff/aidetect/data/processed/audit_B_r1.json'))['exclude'])
rows = [r for c in CORPORA for r in read_jsonl(path(c)) if r['id'] not in excl]
byid = {r['id']: r for r in rows}
gs = defaultdict(Counter)
for r in rows:
    gs[r['group']][r['split']] += 1
fam = {r['group']: r['meta'].get('family') for r in rows}
for g, c in gs.items():
    if c['train'] and c['test']:
        print('group both splits:', g, dict(c), 'group==family', g == fam[g])
# inputs
inp = [r for r in rows if r['meta'].get('inputs')]
print('rows with inputs', len(inp))
ex = inp[0]['meta']['inputs']
print('inputs type', type(ex), (list(ex.keys()) if isinstance(ex, dict) else (type(ex[0]), (list(ex[0].keys()) if isinstance(ex[0], dict) else None))))
# cross-split inputs
allrows = {r['id']: r for c in CORPORA for r in read_jsonl(path(c))}
cross = Counter()
missing = Counter()
detail = []
for r in inp:
    for x in r['meta']['inputs']:
        t = allrows.get(x['id'])
        if t is None:
            missing[(r['subset'], r['split'])] += 1
            continue
        key = (r['subset'], r['split'], '->', t['source'], t['split'], 'excluded' if t['id'] in excl else '')
        cross[key] += 1
for k, v in sorted(cross.items()):
    print(k, v)
print('inputs not found among corpus rows', dict(missing))
sm = [r for r in rows if r['subset'] == 'redteam_r1_style_mimic']
docs = defaultdict(set)
for r in sm:
    docs[r['meta'].get('extra_chunk_of') or r['id']].add(r['split'])
print('r1 style_mimic docs', len(docs), Counter(tuple(sorted(v)) for v in docs.values()))
sm2 = [r for r in rows if r['subset'] == 'redteam_r2_style_mimic']
print('r2 style_mimic rows', Counter(r['split'] for r in sm2))
op = [r for r in rows if 'paraphrase' in r['subset']]
print('paraphrase batches', Counter((r['subset'], r['split']) for r in op))

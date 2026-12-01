import sys, json
from collections import defaultdict, Counter
sys.path.insert(0, '/home/xiaohe/dstuff/aidetect'); sys.path.insert(0, '/home/xiaohe/dstuff/aidetect/results/audit/verify')
from corpus.build import read_jsonl
from corpus.corpora import CORPORA, path
import importlib.util
spec = importlib.util.spec_from_file_location('r2', '/home/xiaohe/dstuff/aidetect/results/audit/verify/v_round2.py')
src = open(spec.origin).read().split('excl = set(')[0]  # only the rule definitions
ns = {}
exec(src, ns)
norm = ns['norm_model']
excl = set(json.load(open('/home/xiaohe/dstuff/aidetect/data/processed/audit_B_r1.json'))['exclude'])
members = defaultdict(Counter)
for c in CORPORA:
    for r in read_jsonl(path(c)):
        if r['id'] in excl or r['split'] != 'train' or r['label'] != 1:
            continue
        members[norm(r['generator'])][r['generator']] += 1
r2 = json.load(open('/home/xiaohe/dstuff/aidetect/results/audit/verify/round2.json'))
keys = sorted({x['norm'] for x in r2['C8']})
out = {k: dict(members.get(k, {})) for k in keys}
for k in keys:
    print(k, out[k])
# names that look related to C8 keys but normalise elsewhere
near = {}
for k in keys:
    base = k.split('-')[0]
    rel = {n: dict(v) for n, v in members.items() if n != k and n.startswith(k[:max(5, len(k) - 3)])}
    if rel:
        near[k] = rel
print('near misses', json.dumps(near)[:3000])
json.dump({'members': out, 'near': near}, open('/home/xiaohe/dstuff/aidetect/results/audit/verify/normcheck.json', 'w'), indent=1)

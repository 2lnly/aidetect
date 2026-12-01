import sys, json
from collections import defaultdict, Counter
sys.path.insert(0, '/home/xiaohe/dstuff/aidetect')
from detector.textutil import shingles
from corpus.evalsets import load_set
V = '/home/xiaohe/dstuff/aidetect/results/audit/verify'
b = {i: (shingles(t), m) for i, t, m in load_set('bias')}
s = {i: (shingles(t), m) for i, t, m in load_set('slop')}
post = defaultdict(list)
for i, (sh, m) in b.items():
    for x in sh:
        post[x].append(i)
pairs = Counter()
labels = Counter()
for i, (sh, m) in s.items():
    if not sh:
        continue
    c = Counter()
    for x in sh:
        for j in post[x]:
            c[j] += 1
    hits = [j for j, v in c.items() if v / len(sh) >= 0.5]
    if hits:
        j = max(hits, key=lambda k: c[k])
        labels[(m['label'], b[j][1]['label'])] += 1
        pairs[(m.get('subset'), m.get('population'))] += 1
print('slop docs with >=50% in a bias doc, by (slop label, bias label):', dict(labels))
print('by slop subset/population:', pairs.most_common(10))
de = json.load(open('/home/xiaohe/dstuff/aidetect/results/docs_eval/slop__fe7f223ad4b900ac.json'))['docs']
pop = Counter(d['group'].get('population') for d in de.values())
print('slop populations', dict(pop))
json.dump({'slop_in_bias_by_label': {f'{a}|{b_}': v for (a, b_), v in labels.items()},
           'slop_in_bias_by_subset': [[list(k), v] for k, v in pairs.most_common()]},
          open(f'{V}/dups.json', 'w'), indent=1)

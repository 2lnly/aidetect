"""Extra checks: which training sources contaminate each set, vendor-rule impact, very-likely tier, cross-set duplicates,
same-model normalisation, TOEFL population, decision-005 rows."""
import sys, json, csv, os, re
from collections import defaultdict, Counter
sys.path.insert(0, '/home/xiaohe/dstuff/aidetect')
from detector.textutil import shingles
from corpus.evalsets import load_set
from corpus.build import read_jsonl
from corpus.corpora import CORPORA, path
ROOT = '/home/xiaohe/dstuff/aidetect'
V = f'{ROOT}/results/audit/verify'
FP = 'fe7f223ad4b900ac'
excl = set(json.load(open(f'{ROOT}/data/processed/audit_B_r1.json'))['exclude'])
rows = [r for c in CORPORA for r in read_jsonl(path(c)) if r['id'] not in excl]
train = [r for r in rows if r['split'] == 'train']
post = defaultdict(list)
for j, r in enumerate(train):
    for x in shingles(r['text']):
        post[x].append(j)
out = {}
# 1. contaminating training sources per set (docs with >= 3 shared with a row of that source)
srcs = {}
for s in ['kaggle', 'gedecmp', 'persuade', 'slop', 'bias', 'splice', 'fewshot', 'ib', 'bench2026']:
    per = Counter()
    for i, t, m in load_set(s):
        c = Counter()
        for x in shingles(t):
            for j in post.get(x, ()):
                c[j] += 1
        hit = {f"{train[j]['source']}|{train[j]['subset']}|label {train[j]['label']}" for j, v in c.items() if v >= 3}
        for h in hit:
            per[h] += 1
    srcs[s] = per.most_common(6)
out['contaminating_sources'] = srcs
for s, v in srcs.items():
    print(s, v)
# 2. very likely tier
B = list(csv.DictReader(open(f'{ROOT}/results/reports/scores_B_r1.csv')))
rep = json.load(open(f'{ROOT}/results/reports/B_r1.json'))
tv = round(rep['thresholds']['0.001'], 5)
vl = Counter((r['view'], r['label']) for r in B if float(r['score']) > tv)
mx = max(float(r['score']) for r in B)
import glob
docs_vl = 0; maxlog = -1e9; n_docs = 0
for f in glob.glob(f'{ROOT}/results/docs_eval/*__{FP}.json'):
    for d in json.load(open(f))['docs'].values():
        n_docs += 1
        if d['logit'] is not None:
            maxlog = max(maxlog, d['logit'])
            docs_vl += d['verdict_default'].startswith('very likely')
out['very_likely'] = {'thr': tv, 'rows_above_by_view_label': {f'{a}|{b}': v for (a, b), v in vl.items()},
                      'max_row_score': mx, 'docs_very_likely': docs_vl, 'n_docs': n_docs, 'max_doc_logit': round(maxlog, 4)}
print(out['very_likely'])
# 3. cross-set duplicates between evaluation sets (>= 50% of a doc's shingles in one doc of another set)
ev = {}
for s in ['bias', 'slop', 'persuade', 'kaggle', 'gedecmp', 'splice', 'ellipse', 'asap_human', 'humdet', 'bench2026', 'fewshot', 'textbook', 'ib', 'famous']:
    for i, t, m in load_set(s):
        ev[(s, i)] = shingles(t)
epost = defaultdict(list)
keys = list(ev)
for k, key in enumerate(keys):
    for x in ev[key]:
        epost[x].append(k)
cross = Counter()
for k, key in enumerate(keys):
    sh = ev[key]
    if not sh:
        continue
    c = Counter()
    for x in sh:
        for kk in epost[x]:
            if keys[kk][0] != key[0]:
                c[kk] += 1
    best = {}
    for kk, v in c.items():
        if v / len(sh) >= 0.5:
            best[keys[kk][0]] = 1
    for s2 in best:
        cross[f'{key[0]} doc in {s2}'] += 1
out['cross_set_dups'] = dict(cross)
print('cross-set', dict(cross))
# 4. vendor-rule impact on C7 OpenAI/other OOF rates
gen_of = {r['id']: r['generator'] for r in rows}
thr = round(rep['thresholds']['0.01'], 5)
fix = {'gpt-j': 'EleutherAI', 'gptj': 'EleutherAI', 'gpt-neo': 'EleutherAI', 'gptneo': 'EleutherAI', 'mgpt': 'other',
       'babbage': 'OpenAI', 'curie': 'OpenAI', 'qwq': 'Alibaba', 'pixtral': 'Mistral', 'ministral': 'Mistral'}
sys.path.insert(0, V)


def vendor(g):
    s = g.lower()
    rules = [(('claude',), 'Anthropic'), (('gpt', 'chatgpt', 'o1', 'o3', 'o4', 'davinci'), 'OpenAI'),
             (('gemini', 'palm', 'bard', 'ulm', 'llmit', 'gemma'), 'Google'), (('llama',), 'Meta'),
             (('deepseek',), 'DeepSeek'), (('grok',), 'xAI'), (('glm',), 'Zhipu'), (('qwen',), 'Alibaba'),
             (('kimi',), 'Moonshot'), (('mistral', 'mixtral'), 'Mistral')]
    for keys_, v in rules:
        if any(k in s for k in keys_):
            return v
    return 'other'


def vendor_fixed(g):
    s = g.lower()
    if s == 'ada':
        return 'OpenAI'
    for k, v in fix.items():
        if k in s:
            return v
    return vendor(g)


agg = defaultdict(lambda: [0, 0])
moved = Counter()
for r in B:
    if r['label'] == '1' and r['view'] in ('oof', 'held_out'):
        g = gen_of[r['id']]
        v = vendor_fixed(g)
        if v != vendor(g):
            moved[(vendor(g), v, r['view'])] += 1
        agg[(v, r['view'])][0] += float(r['score']) > thr
        agg[(v, r['view'])][1] += 1
out['vendor_fixed'] = {f'{a}|{b}': [k, n, round(100 * k / n, 1)] for (a, b), (k, n) in sorted(agg.items())}
out['vendor_moved'] = {f'{a}->{b}|{c}': v for (a, b, c), v in moved.items()}
print('moved', out['vendor_moved'])
for k in ('OpenAI|oof', 'other|oof', 'EleutherAI|oof', 'Alibaba|oof', 'Alibaba|held_out', 'other|held_out', 'Mistral|oof'):
    print(k, out['vendor_fixed'].get(k))
# 5. sources of selected same-model counts
src = defaultdict(Counter)
for r in train:
    if r['label'] == 1:
        src[r['generator']][r['source']] += 1
out['gen_sources'] = {g: dict(src[g]) for g in ('chatgpt-3.5', 'claude', 'gpt-4-1106-preview', 'gpt4', 'GPT4', 'chatgpt', 'ChatGPT', 'llama-3.3-70b-instruct', 'gpt-4o-mini-2024-07-18', 'gpt-4o-mini')}
print(out['gen_sources'])
# 6. TOEFL population: truth-mirror nonnative rows by split/label
tm = Counter((r['subset'], r['split'], r['label']) for r in rows if r['source'] == 'truth-mirror' and 'nonnative' in r['subset'])
out['truth_mirror_nonnative'] = {'|'.join(map(str, k)): v for k, v in tm.items()}
print('truth-mirror nonnative', out['truth_mirror_nonnative'])
bias_toefl = Counter((r['subset'][:6], r['split'], r['label']) for r in rows if r['source'] == 'ChatGPT-Detector-Bias')
out['bias_family_rows'] = {'|'.join(map(str, k)): v for k, v in bias_toefl.items()}
print('ChatGPT-Detector-Bias rows', out['bias_family_rows'])
# 7. decision-005 subset in B_r1 training
rn = Counter((r['split'], r['label']) for r in rows if r['source'] == 'RaidarLLMDetect' and 'News/Human' in r['subset'])
out['raidar_news_human'] = {f'{a}|{b}': v for (a, b), v in rn.items()}
oofh = [x for x in rep.get('oof_human_subsets', []) if x['source'] == 'RaidarLLMDetect']
out['raidar_oof'] = oofh
print('raidar', out['raidar_news_human'], oofh[:2])
json.dump(out, open(f'{V}/extra.json', 'w'), indent=1)

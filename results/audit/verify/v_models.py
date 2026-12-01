"""Independent recomputation of C6-C9."""
import sys, json, csv, os, re
from collections import defaultdict, Counter
sys.path.insert(0, '/home/xiaohe/dstuff/aidetect')
from corpus.build import read_jsonl
from corpus.corpora import CORPORA, path
from sklearn.metrics import roc_auc_score

ROOT = '/home/xiaohe/dstuff/aidetect'
OUT = os.path.join(ROOT, 'results/audit/verify')
FP = 'fe7f223ad4b900ac'
LIKELY = {'likely AI-generated', 'very likely AI-generated'}
POSSIBLY = LIKELY | {'possibly AI-generated / AI-assisted'}
excl = set(json.load(open(os.path.join(ROOT, 'data/processed/audit_B_r1.json')))['exclude'])
rows = [r for c in CORPORA for r in read_jsonl(path(c)) if r['id'] not in excl]
gen_of = {r['id']: r['generator'] for r in rows}
src_of = {r['id']: r['source'] for r in rows}
docmax = json.load(open(os.path.join(OUT, 'doc_maxshared.json')))

SUFFIX = [re.compile(p) for p in (r'-(\d{4}-\d{2}-\d{2}|\d{8})$', r'-\d{4}$', r'-preview$', r'-latest$')]


def norm(g):
    s = g.lower().split('/')[-1]
    for _ in range(2):
        for p in SUFFIX:
            s = p.sub('', s)
    return re.sub(r'(\d)-(\d)', r'\1.\2', s)


def vendor(g):
    s = g.lower()
    rules = [(('claude',), 'Anthropic'), (('gpt', 'chatgpt', 'o1', 'o3', 'o4', 'davinci'), 'OpenAI'),
             (('gemini', 'palm', 'bard', 'ulm', 'llmit', 'gemma'), 'Google'), (('llama',), 'Meta'),
             (('deepseek',), 'DeepSeek'), (('grok',), 'xAI'), (('glm',), 'Zhipu'), (('qwen',), 'Alibaba'),
             (('kimi',), 'Moonshot'), (('mistral', 'mixtral'), 'Mistral')]
    for keys, v in rules:
        if any(k in s for k in keys):
            return v
    return 'other'


train_ai = Counter()
train_ai_src = defaultdict(Counter)
for r in rows:
    if r['split'] == 'train' and r['label'] == 1:
        train_ai[norm(r['generator'])] += 1
        train_ai_src[norm(r['generator'])][r['source']] += 1

# ---- C6
def load(s):
    return json.load(open(os.path.join(ROOT, f'results/docs_eval/{s}__{FP}.json')))['docs']


human_of = {'fewshot': 'persuade', 'asap_claude': 'asap_human'}
c6 = []
for s in ['asap_claude', 'bench2026', 'bias', 'fewshot', 'fullia', 'gedecmp', 'humdet', 'kaggle', 'own', 'slop']:
    docs = load(s)
    hdocs = load(human_of.get(s, s))
    hum = [d['logit'] for d in hdocs.values() if d['label'] == 0 and d['logit'] is not None]
    byg = defaultdict(list)
    for i, d in docs.items():
        if d['label'] == 1:
            byg[d['group']['generator']].append((i, d))
    for g in sorted(byg):
        ds = [(i, d) for i, d in byg[g] if d['logit'] is not None]
        n = len(ds)
        lk = sum(d['verdict_default'] in LIKELY for _, d in ds)
        ps = sum(d['verdict_default'] in POSSIBLY for _, d in ds)
        au = None
        if hum:
            ys = [0] * len(hum) + [1] * n
            au = round(roc_auc_score(ys, hum + [d['logit'] for _, d in ds]), 4)
        clean = [(i, d) for i, d in ds if docmax[f'{s}|{i}'] < 3]
        lk_c = sum(d['verdict_default'] in LIKELY for _, d in clean)
        c6.append({'set': s, 'generator': g, 'vendor': vendor(g), 'n': n, 'n_all': len(byg[g]),
                   'likely': [lk, round(100 * lk / n, 1)], 'possibly': [ps, round(100 * ps / n, 1)],
                   'auroc': au, 'n_hum': len(hum), 'norm': norm(g), 'same_model_rows': train_ai[norm(g)],
                   'same_model_sources': dict(train_ai_src[norm(g)]),
                   'n_ge3': n - len(clean), 'likely_clean': [lk_c, len(clean), round(100 * lk_c / len(clean), 1) if clean else None]})
for x in c6:
    print(x['set'], x['generator'], x['vendor'], x['n'], x['likely'], x['possibly'], x['auroc'], x['n_hum'],
          x['norm'], x['same_model_rows'], 'ge3', x['n_ge3'], 'clean', x['likely_clean'])

# ---- C7 / C8 / C9
def scores(run):
    return list(csv.DictReader(open(os.path.join(ROOT, f'results/reports/scores_{run}.csv'))))


B = scores('B_r1')
thrB = round(json.load(open(os.path.join(ROOT, 'results/reports/B_r1.json')))['thresholds']['0.01'], 5)
c7 = defaultdict(lambda: {'oof': [0, 0], 'held_out': [0, 0]})
unknown_gen = 0
for r in B:
    if r['label'] != '1' or r['view'] not in ('oof', 'held_out'):
        continue
    g = gen_of.get(r['id'])
    if g is None:
        unknown_gen += 1
        continue
    v = vendor(g)
    c7[v][r['view']][1] += 1
    c7[v][r['view']][0] += float(r['score']) > thrB
print('C7 (unknown ids)', unknown_gen)
c7o = {}
for v in sorted(c7):
    o, h = c7[v]['oof'], c7[v]['held_out']
    c7o[v] = {'oof': [o[0], o[1], round(100 * o[0] / o[1], 1) if o[1] else None],
              'held_out': [h[0], h[1], round(100 * h[0] / h[1], 1) if h[1] else None]}
    print(v, c7o[v])

# vendor-rule oddities among AI rows in oof/held_out
odd = Counter()
for r in B:
    if r['label'] == '1' and r['view'] in ('oof', 'held_out'):
        g = gen_of[r['id']]
        gl = g.lower()
        if any(k in gl for k in ('gpt-j', 'gptj', 'gpt-neo', 'gptneo', 'mgpt', 'babbage', 'curie', 'ada', 'pixtral',
                                 'ministral', 'qwq', 'unknown', 'gemma')) or gl in ('gpt', 'ada'):
            odd[(g, vendor(g), r['view'])] += 1
print('vendor oddities', sorted(odd.items()))

A = scores('A_r1')
thrA = round(json.load(open(os.path.join(ROOT, 'results/reports/A_r1.json')))['thresholds']['0.01'], 5)
print('thresholds A', thrA, 'B', thrB)


def fam_stats(rs, thr):
    ys = [int(r['label']) for r in rs]
    ss = [float(r['score']) for r in rs]
    ai = [s for y, s in zip(ys, ss) if y == 1]
    hu = [s for y, s in zip(ys, ss) if y == 0]
    return {'n': len(rs), 'auroc': round(roc_auc_score(ys, ss), 4) if ai and hu else None,
            'tpr': [sum(s > thr for s in ai), len(ai), round(100 * sum(s > thr for s in ai) / len(ai), 1)] if ai else None,
            'fpr': [sum(s > thr for s in hu), len(hu), round(100 * sum(s > thr for s in hu) / len(hu), 1)] if hu else None}


c8 = {}
fa = defaultdict(list)
fb = defaultdict(list)
for r in A:
    if r['view'] == 'held_out':
        fa[r['heldout_family']].append(r)
for r in B:
    if r['view'] == 'held_out':
        fb[r['heldout_family']].append(r)
for f in sorted(set(fa) | set(fb)):
    a = fam_stats(fa[f], thrA) if fa.get(f) else None
    b = fam_stats(fb[f], thrB) if fb.get(f) else None
    same_ids = (set(r['id'] for r in fa.get(f, [])) == set(r['id'] for r in fb.get(f, [])))
    c8[f] = {'A': a, 'B': b, 'same_ids': same_ids}
    print(f, 'A', a, 'B', b, 'same ids', same_ids)

# C9
B2 = scores('B_r2')
m2 = {r['id']: r['score'] for r in B2}
same = sum(m2.get(r['id']) == r['score'] for r in B)
print('C9 identical', same, 'of', len(B), 'B2 rows', len(B2), 'ids equal', set(m2) == {r['id'] for r in B})
# also: are the views/labels identical, and does the superseded B_r1 differ?
Bs = {r['id']: r['score'] for r in csv.DictReader(open(os.path.join(ROOT, 'results/reports/superseded/scores_B_r1_per_fold_rounds.csv')))}
Bs2 = {r['id']: r['score'] for r in csv.DictReader(open(os.path.join(ROOT, 'results/reports/superseded/scores_B_r2_per_fold_rounds.csv')))}
same_sup = sum(Bs2.get(i) == s for i, s in Bs.items())
diff_b_sup = sum(Bs.get(r['id']) != r['score'] for r in B)
print('superseded r1 vs r2 identical', same_sup, 'of', len(Bs), '; B_r1 vs superseded B_r1 differing', diff_b_sup)
by_view_diff = Counter(r['view'] for r in B if m2.get(r['id']) != r['score'])
json.dump({'C6': c6, 'C7': c7o, 'C8': c8, 'C9': {'identical': same, 'n': len(B), 'diff_by_view': by_view_diff,
           'superseded_identical': same_sup, 'superseded_n': len(Bs)},
           'thr': {'A': thrA, 'B': thrB}, 'vendor_oddities': [[list(k), v] for k, v in odd.items()]},
          open(os.path.join(OUT, 'models.json'), 'w'), indent=1)

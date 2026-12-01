"""Parse the claims tables and compare every row with the independent recomputation."""
import json, re
ROOT = '/home/xiaohe/dstuff/aidetect'
V = f'{ROOT}/results/audit/verify'
md = open(f'{ROOT}/results/audit/claims__fe7f223ad4b900ac.md').read()
contam = json.load(open(f'{V}/contam.json'))
models = json.load(open(f'{V}/models.json'))


def section(title):
    i = md.index(title)
    j = md.find('\n### ', i + 1)
    return md[i:j if j > 0 else None]


def table(sec):
    rows = [l for l in sec.splitlines() if l.startswith('|') and not l.startswith('|---')]
    return [[c.strip() for c in l.strip('|').split('|')] for l in rows[1:]]


def pct(x):
    """'45.8% (n 48)' -> (45.8, 48); '–' -> None"""
    m = re.match(r'([\d.]+)% \(n (\d+)\)', x.strip())
    return (float(m.group(1)), int(m.group(2))) if m else None


def pair(x):
    a, b = [s.strip() for s in x.split(' / ')]
    return a, b


mism = {'C1': [], 'C6': [], 'C7': [], 'C8': []}
checked = {}
# C1
t = table(section('### C1.'))
checked['C1'] = len(t)
for r in t:
    s = r[0]
    me = contam['C1'][s]
    exp = {'docs': int(r[1]), 'ge3': int(r[2]), 'ge10': int(r[3]), 'ge30': int(r[4]), 'largest': float(r[5])}
    got = {'docs': me['docs'], 'ge3': me['ge3'], 'ge10': me['ge10'], 'ge30': me['ge30pct_one_row'],
           'largest': me['largest_one_row_share']}
    got_union = {'ge30': me['ge30pct_union'], 'largest': me['largest_union_share']}
    for k in exp:
        if exp[k] != got[k]:
            mism['C1'].append([s, k, exp[k], got[k], 'union-share value: ' + str(got_union.get(k))])
    a_all, a_clean = pair(r[6])
    for v, key in ((a_all, 'auroc_all'), (a_clean, 'auroc_clean')):
        e = None if v == '–' else float(v)
        if e != me[key]:
            mism['C1'].append([s, key, e, me[key]])
    for col, name in ((7, 'human_likely'), (8, 'ai_likely')):
        x_all, x_clean = pair(r[col])
        for v, view in ((x_all, 'all'), (x_clean, 'clean')):
            e = pct(v)
            k, n, p = me[f'{name}_{view}']
            g = None if n == 0 else (p, n)
            if e != g:
                mism['C1'].append([s, f'{name}_{view}', e, g])
# C6
t = table(section('### C6.'))
checked['C6'] = len(t)
mine = {(x['set'], x['generator']): x for x in models['C6']}
for r in t:
    x = mine.get((r[0], r[1]))
    if x is None:
        mism['C6'].append([r[0], r[1], 'row not recomputed'])
        continue
    au = re.match(r'(\S+) \((\d+)\)', r[6])
    exp = {'vendor': r[2], 'n': int(r[3]), 'likely': pct(r[4]), 'possibly': pct(r[5]),
           'auroc': None if au.group(1) == '–' else float(au.group(1)), 'n_hum': int(au.group(2)), 'same': int(r[7])}
    got = {'vendor': x['vendor'], 'n': x['n'], 'likely': (x['likely'][1], x['n']), 'possibly': (x['possibly'][1], x['n']),
           'auroc': x['auroc'], 'n_hum': x['n_hum'], 'same': x['same_model_rows']}
    for k in exp:
        if exp[k] != got[k]:
            mism['C6'].append([r[0], r[1], k, exp[k], got[k]])
extra = set(mine) - {(r[0], r[1]) for r in t}
if extra:
    mism['C6'].append(['rows recomputed but missing from claim', sorted(extra)])
# C7
t = table(section('### C7.'))
checked['C7'] = len(t)
for r in t:
    x = models['C7'][r[0]]
    for col, view in ((1, 'oof'), (2, 'held_out')):
        e = pct(r[col])
        g = (x[view][2], x[view][1])
        if e != g:
            mism['C7'].append([r[0], view, e, g])
# C8
t = table(section('### C8.'))
checked['C8'] = len(t)
for r in t:
    f = r[0]
    x = models['C8'][f]
    if int(r[1]) != (x['A'] or x['B'])['n']:
        mism['C8'].append([f, 'n', r[1], (x['A'] or x['B'])['n']])
    au = pair(r[2]); tp = pair(r[3]); fp = pair(r[4])
    for i, m in enumerate(('A', 'B')):
        st = x[m]
        e_au = None if au[i] == '–' else float(au[i])
        g_au = st['auroc'] if st else None
        if e_au != g_au:
            mism['C8'].append([f, m, 'auroc', e_au, g_au])
        for lab, col, key in (('tpr', tp, 'tpr'), ('fpr', fp, 'fpr')):
            e = pct(col[i])
            g = (st[key][2], st[key][1]) if st and st[key] else None
            if e != g:
                mism['C8'].append([f, m, lab, e, g])
json.dump({'rows_checked': checked, 'mismatches': mism}, open(f'{V}/compare.json', 'w'), indent=1)
print(checked)
for k, v in mism.items():
    print(k, len(v))
    for m in v:
        print('   ', m)

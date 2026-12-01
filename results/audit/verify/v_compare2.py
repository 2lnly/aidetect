import json, re
ROOT = '/home/xiaohe/dstuff/aidetect'
V = f'{ROOT}/results/audit/verify'
md = open(f'{ROOT}/results/audit/claims__fe7f223ad4b900ac.md').read()
r2 = json.load(open(f'{V}/round2.json'))
contam = json.load(open(f'{V}/contam.json'))


def section(t):
    i = md.index(t); j = md.find('\n### ', i + 1)
    return md[i:j if j > 0 else None]


def table(sec):
    rs = [l for l in sec.splitlines() if l.startswith('|') and not l.startswith('|---')]
    return [[c.strip() for c in l.strip('|').split('|')] for l in rs[1:]]


def pct(x):
    m = re.match(r'([\d.]+)% \(n (\d+)\)', x.strip())
    return (float(m.group(1)), int(m.group(2))) if m else None


mism = {'C1': [], 'C8': [], 'C9': []}
t = table(section('### C1.'))
for r in t:
    me = contam['C1'][r[0]]
    a, b = [x.strip() for x in r[4].split('/')]
    c, d = [x.strip() for x in r[5].split('/')]
    exp = [int(r[1]), int(r[2]), int(r[3]), int(a), int(b), float(c), float(d)]
    got = [me['docs'], me['ge3'], me['ge10'], me['ge30pct_union'], me['ge30pct_one_row'], me['largest_union_share'], me['largest_one_row_share']]
    if exp != got:
        mism['C1'].append([r[0], exp, got])
n1 = len(t)
t = table(section('### C8.'))
mine = {(x['set'], x['generator']): x for x in r2['C8']}
for r in t:
    x = mine.get((r[0], r[1]))
    au = re.match(r'(\S+) \((\d+)\)', r[8])
    sm = re.match(r'(\d+)(?: \((.+) (\d+)\))?$', r[9])
    exp = {'norm': r[2], 'vendor': r[3], 'n': int(r[4]), 'likely': pct(r[5]), 'likely_clean': pct(r[6]),
           'possibly': pct(r[7]), 'auroc': None if au.group(1) == '–' else float(au.group(1)), 'n_hum': int(au.group(2)),
           'same': int(sm.group(1)), 'top': [sm.group(2), int(sm.group(3))] if sm.group(2) else None}
    got = {'norm': x['norm'], 'vendor': x['vendor'], 'n': x['n'], 'likely': tuple(x['likely']),
           'likely_clean': tuple(x['likely_clean']) if x['likely_clean'] else None, 'possibly': tuple(x['possibly']),
           'auroc': x['auroc'], 'n_hum': x['n_hum'], 'same': x['same'], 'top': x['top']}
    for k in exp:
        if exp[k] != got[k]:
            mism['C8'].append([r[0], r[1], k, exp[k], got[k]])
n8 = len(t)
t = table(section('### C9.'))
for r in t:
    for col, view in ((1, 'oof'), (2, 'held_out')):
        e = pct(r[col]); g = r2['C9'].get(f'{r[0]}|{view}')
        if e != (tuple(g) if g else None):
            mism['C9'].append([r[0], view, e, g])
n9 = len(t)
json.dump({'rows_checked': {'C1': n1, 'C8': n8, 'C9': n9}, 'mismatches': mism}, open(f'{V}/compare_round2.json', 'w'), indent=1)
print(n1, n8, n9, json.dumps(mism, indent=1))

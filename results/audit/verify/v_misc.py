"""C10, C11, C15, C16 checks."""
import sys, json, glob, os, hashlib, re
sys.path.insert(0, '/home/xiaohe/dstuff/aidetect')
from collections import Counter
from importlib import metadata
from corpus.evalsets import load_set
ROOT = '/home/xiaohe/dstuff/aidetect'
out = {}
# C10
fps = Counter()
for f in glob.glob(f'{ROOT}/results/docs_eval/*.json'):
    name_fp = os.path.basename(f).rsplit('__', 1)[1][:-5]
    inner = json.load(open(f))['fingerprint']
    fps[(name_fp, inner)] += 1
out['C10_docs_eval'] = {f'{a}/{b}': v for (a, b), v in fps.items()}
ev = Counter(json.load(open(f))['fingerprint'] for f in glob.glob(f'{ROOT}/results/eval/*.json'))
out['C10_eval_summaries'] = dict(ev)
out['C10_other_caches'] = sorted(os.path.basename(p) for p in glob.glob(f'{ROOT}/results/**/*__*.json', recursive=True)
                                 if 'fe7f223ad4b900ac' not in p and 'baseline_' not in p)
# C11
c11 = {}
for f in sorted(glob.glob(f'{ROOT}/results/reports/*.json') + glob.glob(f'{ROOT}/results/reports/superseded/*.json')):
    r = json.load(open(f))
    c11[os.path.relpath(f, ROOT)] = {'fingerprint': r.get('fingerprint'), 'held_out_auroc': round(r['views']['held_out']['auroc'], 4),
                                     'n_rounds': r.get('n_rounds'), 'fold_rounds': r.get('fold_rounds'),
                                     'thr_0.01': r['thresholds']['0.01']}
out['C11'] = c11
# other bundles' fingerprints
out['C11_bundle_dirs'] = {d: open(f'{ROOT}/{d}/fingerprint.txt').read().strip() for d in
                          ('results/bundle_A_r1', 'results/bundle_B_r1', 'results/bundle_B_r2', 'bundle')
                          if os.path.exists(f'{ROOT}/{d}/fingerprint.txt')}
# C15
c15 = {}
texts = {}
for f in sorted(glob.glob(f'{ROOT}/results/bench/baseline_*.json')):
    b = json.load(open(f))
    s = os.path.basename(f).split('__')[1][:-5]
    if s not in texts:
        texts[s] = {i: hashlib.sha256(t.encode('utf-8')).hexdigest() for i, t, m in load_set(s)}
    frozen = set(json.load(open(f'{ROOT}/data/processed/eval_{s}_ids.json')))
    ids = set(b['docs'])
    sha_ok = sum(texts[s].get(i) == d.get('sha256') for i, d in b['docs'].items())
    none_p = sum(d.get('p_ai') is None for d in b['docs'].values())
    c15[os.path.basename(f)] = {'revision': b.get('revision'), 'complete': b.get('complete'), 'n': len(b['docs']),
                                'ids_equal_frozen': ids == frozen, 'sha_match': sha_ok, 'p_ai_none': none_p}
out['C15'] = c15
# C16
lock = open(f'{ROOT}/requirements.lock.txt').read().splitlines()
want = ['lightgbm', 'numpy', 'scikit-learn', 'torch', 'transformers']
c16 = {}
for w in want:
    line = [l for l in lock if re.match(rf'^{re.escape(w)}==', l, re.I)]
    try:
        inst = metadata.version(w)
    except Exception as e:
        inst = None
    c16[w] = {'lock': line, 'installed': inst}
out['C16'] = c16
out['C16_lock_lines'] = len([l for l in lock if '==' in l])
# lock vs installed for all pinned packages
mism = []
for l in lock:
    m = re.match(r'^([A-Za-z0-9_.\-]+)==([^\s;]+)', l)
    if m:
        try:
            v = metadata.version(m.group(1))
        except Exception:
            v = None
        if v != m.group(2):
            mism.append([m.group(1), m.group(2), v])
out['C16_lock_vs_installed_mismatch'] = mism
json.dump(out, open(f'{ROOT}/results/audit/verify/misc.json', 'w'), indent=1)
print(json.dumps(out, indent=1)[:6000])

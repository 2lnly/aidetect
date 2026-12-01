"""Round 2: re-check the changed claims C1, C5, C6, C7, C8, C9, C12, C13, C14, C16.
norm_model/ALIASES/SET_ALIASES/VENDORS are transcribed from the definitions in scripts/audit_m6.py (the rule under
test); everything else is this verifier's own code."""
import sys, json, csv, os, re, glob, subprocess
from collections import defaultdict, Counter
from datetime import datetime, timezone, timedelta
sys.path.insert(0, '/home/xiaohe/dstuff/aidetect')
from detector.textutil import shingles
from corpus.evalsets import load_set
from corpus.build import read_jsonl
from corpus.corpora import CORPORA, path
from sklearn.metrics import roc_auc_score
ROOT = '/home/xiaohe/dstuff/aidetect'
V = f'{ROOT}/results/audit/verify'
FP = 'fe7f223ad4b900ac'
SETS = ['asap_claude', 'asap_human', 'bench2026', 'bias', 'ellipse', 'famous', 'fewshot', 'fullia', 'gedecmp',
        'humdet', 'ib', 'kaggle', 'mixed', 'own', 'persuade', 'slop', 'splice', 'textbook']
LIKELY = {'likely AI-generated', 'very likely AI-generated'}
POSSIBLY = LIKELY | {'possibly AI-generated / AI-assisted'}

# ---- rule under test (transcribed)
ALIASES = {
    "chatgpt": "gpt-3.5-turbo", "chatgpt-3.5": "gpt-3.5-turbo", "chatgpt-turbo": "gpt-3.5-turbo",
    "gpt-3.5": "gpt-3.5-turbo", "chatgpt-4o": "gpt-4o", "gpt-4-1106": "gpt-4-turbo", "gpt-4-0125": "gpt-4-turbo",
    "gpt-4turbo": "gpt-4-turbo", "claude-instant": "claude-instant", "claude-3haiku": "claude-3-haiku",
    "claude-3.5-haiku": "claude-3-5-haiku", "claude-3.5-sonnet": "claude-3-5-sonnet", "gptj": "gpt-j",
    "gptj-6b": "gpt-j", "gpt-j-6b": "gpt-j", "gptneo": "gpt-neo", "gptneo-2.7b": "gpt-neo", "gpt-neo-2.7b": "gpt-neo",
}
SET_ALIASES = {("kaggle", "chat-gpt"): "gpt-4"}


def norm_model(g, set_name=None):
    if (set_name, g) in SET_ALIASES:
        return SET_ALIASES[(set_name, g)]
    g = (g or "unknown").lower().strip().split("/")[-1].replace("_", "-")
    g = re.sub(r"^(llama|qwen|gpt|gemma|claude|glm)(?=\d)", r"\1-", g)
    for _ in range(3):
        if g in ALIASES:
            return ALIASES[g]
        g = re.sub(r"-(xhigh|high|medium|low|adaptive|16k|thinking|reasoning|instruct|it|beta|exp|"
                   r"20\d{6}|20\d\d-\d\d-\d\d|\d{4}|\d\d-\d\d|preview|latest)$", "", g)
    g = re.sub(r"(?<=\d)-(?=\d(?![\db]))", ".", g)
    g = re.sub(r"^(claude-\d)\.(\d)-", r"\1-\2-", g)
    return ALIASES.get(g, g)


VENDORS = [
    (r"claude", "Anthropic"), (r"gpt-?j|gpt-?neo", "EleutherAI"), (r"gpt|chatgpt|davinci|babbage|curie|^ada$|"
                                                                  r"(^|[^a-z0-9])o[134]([^0-9]|$)", "OpenAI"),
    (r"gemini|palm|bard|ulm|llmit|gemma|flan-?t5|bison", "Google"), (r"llama|^opt|muse-spark", "Meta"),
    (r"deepseek", "DeepSeek"), (r"grok", "xAI"), (r"glm", "Zhipu"), (r"qwen|qwq", "Alibaba"), (r"kimi", "Moonshot"),
    (r"mistral|mixtral|pixtral", "Mistral"), (r"bloom", "BigScience"), (r"falcon", "TII"),
    (r"cohere|command", "Cohere"), (r"dolly", "Databricks"), (r"phi", "Microsoft")]


def vendor(g):
    g = (g or "").lower()
    for k, v in VENDORS:
        if re.search(k, g):
            return v
    return "other"


excl = set(json.load(open(f'{ROOT}/data/processed/audit_B_r1.json'))['exclude'])
rows = [r for c in CORPORA for r in read_jsonl(path(c)) if r['id'] not in excl]
train = [r for r in rows if r['split'] == 'train']
contam = json.load(open(f'{V}/contam.json'))
docmax = json.load(open(f'{V}/doc_maxshared.json'))
out = {}

# ---- C6: cross-set duplicates over all 18 sets
ev = {}
for s in SETS:
    for i, t, m in load_set(s):
        ev[(s, i)] = shingles(t)
keys = list(ev)
epost = defaultdict(list)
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
    hit_sets = {keys[kk][0] for kk, v in c.items() if v / len(sh) >= 0.5}
    for s2 in hit_sets:
        cross[f'{key[0]} -> {s2}'] += 1
out['C6'] = dict(cross)
print('C6', dict(cross))

# ---- C7: very likely tier on documents
vl, mx, n = 0, -1e9, 0
for s in SETS:
    for d in json.load(open(f'{ROOT}/results/docs_eval/{s}__{FP}.json'))['docs'].values():
        n += 1
        vl += d['verdict_default'] == 'very likely AI-generated'
        if d['logit'] is not None:
            mx = max(mx, d['logit'])
thr_vl = round(json.load(open(f'{ROOT}/results/reports/B_r1.json'))['thresholds']['0.001'], 5)
out['C7'] = {'docs': n, 'very_likely': vl, 'max_logit': round(mx, 3), 'threshold': thr_vl}
print('C7', out['C7'])

# ---- C8
cnt = Counter()
src = defaultdict(Counter)
for r in train:
    if r['label'] == 1:
        k = norm_model(r['generator'])
        cnt[k] += 1
        src[k][r['source']] += 1
human_of = {'fewshot': 'persuade', 'asap_claude': 'asap_human'}


def load(s):
    return json.load(open(f'{ROOT}/results/docs_eval/{s}__{FP}.json'))['docs']


c8 = []
for s in ['asap_claude', 'bench2026', 'bias', 'fewshot', 'fullia', 'gedecmp', 'humdet', 'kaggle', 'own', 'slop']:
    docs = load(s)
    hum = [d['logit'] for d in load(human_of.get(s, s)).values() if d['label'] == 0 and d['logit'] is not None]
    byg = defaultdict(list)
    for i, d in docs.items():
        if d['label'] == 1 and d['logit'] is not None:
            byg[d['group']['generator']].append((i, d))
    for g in sorted(byg):
        ds = byg[g]
        nn = len(ds)
        lk = sum(d['verdict_default'] in LIKELY for _, d in ds)
        ps = sum(d['verdict_default'] in POSSIBLY for _, d in ds)
        cl = [d for i, d in ds if docmax[f'{s}|{i}'] < 3]
        lkc = sum(d['verdict_default'] in LIKELY for d in cl)
        au = round(roc_auc_score([0] * len(hum) + [1] * nn, hum + [d['logit'] for _, d in ds]), 4) if hum else None
        nm = norm_model(g, s)
        top = src[nm].most_common(1)
        c8.append({'set': s, 'generator': g, 'norm': nm, 'vendor': vendor(g), 'n': nn,
                   'likely': (round(100 * lk / nn, 1), nn), 'likely_clean': (round(100 * lkc / len(cl), 1), len(cl)) if cl else None,
                   'possibly': (round(100 * ps / nn, 1), nn), 'auroc': au, 'n_hum': len(hum),
                   'same': cnt[nm], 'top': list(top[0]) if top else None})
out['C8'] = c8

# ---- C9
B = list(csv.DictReader(open(f'{ROOT}/results/reports/scores_B_r1.csv')))
thr = round(json.load(open(f'{ROOT}/results/reports/B_r1.json'))['thresholds']['0.01'], 5)
gen_of = {r['id']: r['generator'] for r in rows}
agg = defaultdict(lambda: [0, 0])
for r in B:
    if r['label'] == '1' and r['view'] in ('oof', 'held_out'):
        v = vendor(gen_of[r['id']])
        agg[(v, r['view'])][1] += 1
        agg[(v, r['view'])][0] += float(r['score']) > thr
out['C9'] = {f'{v}|{w}': (round(100 * k / n_, 1), n_) for (v, w), (k, n_) in agg.items()}
# questionable vendor assignments under the new map
q = Counter()
for r in B:
    if r['label'] == '1' and r['view'] in ('oof', 'held_out'):
        g = gen_of[r['id']]
        if re.search(r'optimus|mgpt|^mpt|cypher|horizon|quasar|sonoma|sherlock|pony|hunter|^gpt$|unknown', g.lower()):
            q[(g, vendor(g), r['view'])] += 1
out['C9_questionable'] = [[list(k), v] for k, v in sorted(q.items())]

# ---- C12
fps = Counter()
for f in glob.glob(f'{ROOT}/results/docs_eval/*.json'):
    fps[json.load(open(f))['fingerprint']] += 1
out['C12'] = dict(fps)
# ---- C13
c13 = {}
for f in sorted(glob.glob(f'{ROOT}/results/**/*.json', recursive=True)):
    if '/audit/' in f or '/docs_eval/' in f or '/eval/' in f or '/bench/' in f or '/feats/' in f:
        continue
    try:
        r = json.load(open(f))
    except Exception:
        continue
    if isinstance(r, dict) and isinstance(r.get('views'), dict) and 'held_out' in r['views']:
        c13[os.path.relpath(f, ROOT)] = [r.get('fingerprint'), round(r['views']['held_out']['auroc'], 4)]
out['C13'] = c13
# ---- C14
def first_commit(p):
    o = subprocess.run(['git', '-C', ROOT, 'log', '--diff-filter=A', '--format=%h %aI', '--', p],
                       capture_output=True, text=True).stdout.strip().splitlines()
    return o[-1] if o else None


c14 = {p: first_commit(p) for p in ['docs/decisions/001-parity.md', 'docs/decisions/005-raidar-news-labels.md',
                                    'docs/decisions/006-eval-copies-in-training.md', 'docs/decisions/007-larger-reader-pair.md',
                                    'results/reports/B_r1.json', 'results/reports/A_r1.json',
                                    'results/eval/bias__fe7f223ad4b900ac.json']}
tz = timezone(timedelta(hours=8))
mt = {s: datetime.fromtimestamp(os.stat(f'{ROOT}/results/eval/{s}__{FP}.json').st_mtime, tz).isoformat(timespec='seconds')
      for s in SETS}
out['C14'] = {'first_commits': c14, 'eval_summary_mtimes': mt,
              'decisions': sorted(os.path.basename(p) for p in glob.glob(f'{ROOT}/docs/decisions/*.md'))}
# ---- C16 (two new rows)
prov = [l.split('\t') for l in open(f'{ROOT}/data/raw/_provenance.tsv').read().splitlines()]
c16 = {}
for d in ('models/qwen3-4b', 'models/qwen3-8b'):
    row = [p for p in prov if p[0] == d]
    meta = set()
    for mf in glob.glob(f'{ROOT}/{d}/.cache/**/*.metadata', recursive=True):
        meta.add(open(mf).readline().strip())
    c16[d] = {'tsv': row[0][1:4] if row else None, 'local_metadata_commits': sorted(meta), 'exists': os.path.isdir(f'{ROOT}/{d}')}
out['C16'] = c16
json.dump(out, open(f'{V}/round2.json', 'w'), indent=1)
print('C9', sorted(out['C9'].items()))
print('C9 questionable', out['C9_questionable'])
print('C12', out['C12'])
print('C13', out['C13'])
print('C14', out['C14'])
print('C16', out['C16'])

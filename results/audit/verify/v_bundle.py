"""Read bundle/model.pkl without executing project/library code: every non-numpy class is replaced by a stub."""
import pickle, hashlib, json, sys
P = '/home/xiaohe/dstuff/aidetect/bundle/model.pkl'
raw = open(P, 'rb').read()
fp = hashlib.sha256(raw).hexdigest()[:16]
stubs = {}


def make_stub(mod, name):
    key = f'{mod}.{name}'
    if key not in stubs:
        def __new__(cls, *a, **k):
            o = object.__new__(cls)
            o.__dict__['_args'] = a
            return o
        def __init__(self, *a, **k):
            self.__dict__['_args'] = a
        def __setstate__(self, s):
            self.__dict__['_state'] = s
        def __call__(self, *a, **k):
            return make_stub('call', name)(*a)
        stubs[key] = type(name, (), {'__new__': __new__, '__init__': __init__, '__setstate__': __setstate__,
                                      '__call__': __call__, '_qual': key})
    return stubs[key]


class Safe(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith('numpy') or (mod == 'builtins' and name in ('set', 'frozenset', 'slice', 'complex', 'bytearray')) \
                or mod == 'collections' and name in ('OrderedDict', 'defaultdict'):
            return super().find_class(mod, name)
        return make_stub(mod, name)


det = Safe(open(P, 'rb')).load()
st = det.__dict__.get('_state', det.__dict__)
print('fingerprint', fp)
print('top class', type(det)._qual)
print('classes seen', sorted(stubs))
print('keys', sorted(st.keys()) if isinstance(st, dict) else type(st))
out = {'fingerprint_sha256_16': fp}
for k in ('schema_version', 'n_rounds', 'fold_rounds', 'thresholds', 'features', 'model', 'params'):
    if isinstance(st, dict) and k in st:
        v = st[k]
        try:
            v = v.tolist()
        except Exception:
            pass
        print(k, v)
        out[k] = v if isinstance(v, (int, float, str, list, dict)) else repr(v)
# booster: count trees in the model string if present
b = st.get('booster') if isinstance(st, dict) else None
if b is not None:
    s = b.__dict__.get('_state')
    if isinstance(s, dict):
        ms = s.get('handle') or s.get('model_str') or ''
        if isinstance(ms, bytes):
            ms = ms.decode('utf-8', 'replace')
        if isinstance(ms, str):
            out['booster_trees'] = ms.count('\nTree=')
            print('booster trees', out['booster_trees'], 'state keys', list(s.keys()))
json.dump(out, open('/home/xiaohe/dstuff/aidetect/results/audit/verify/bundle.json', 'w'), indent=1, default=str)
s = b.__dict__['_state']
h = s.get('_handle')
if isinstance(h, bytes):
    h = h.decode('utf-8', 'replace')
if isinstance(h, str):
    trees = h.count('\nTree=')
    print('booster trees (from _handle model string)', trees)
    out['booster_trees'] = trees
    json.dump(out, open('/home/xiaohe/dstuff/aidetect/results/audit/verify/bundle.json', 'w'), indent=1, default=str)
med = sorted(st['fold_rounds'])[len(st['fold_rounds']) // 2]
print('median of fold rounds', med)

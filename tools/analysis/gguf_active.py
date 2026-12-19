import json, sys, urllib.request
sys.path.insert(0, 'tools')
from gguf_q6k import Reader
TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 29: 'IQ1_M', 30: 'BF16', 39: 'MXFP4'}
BPW = {'F32': 32, 'F16': 16, 'BF16': 16, 'Q8_0': 8.5, 'Q6_K': 6.5625, 'Q5_K': 5.5, 'Q5_0': 5.5, 'Q5_1': 6, 'Q4_K': 4.5, 'Q4_0': 4.5, 'Q4_1': 5, 'Q3_K': 3.4375, 'Q2_K': 2.625, 'IQ4_NL': 4.5, 'IQ4_XS': 4.25, 'IQ3_S': 3.44, 'IQ3_XXS': 3.06, 'IQ2_S': 2.5, 'IQ2_XS': 2.31, 'IQ2_XXS': 2.06, 'MXFP4': 4.25}
def header(url, n=24 << 20):
    req = urllib.request.Request(url, headers={'Range': f'bytes=0-{n - 1}'})
    buf = urllib.request.urlopen(req, timeout=90).read()
    r = Reader(buf); r.pos = 4; r.u32(); nt = r.u64(); nkv = r.u64()
    meta = {}
    for _ in range(nkv):
        k = r.string(); v = r.value(r.u32())
        if not isinstance(v, list): meta[k] = v
    ts = {}
    for _ in range(nt):
        name = r.string(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]; tt = r.u32(); r.u64()
        ts[name] = (dims, TYPES.get(tt, tt))
    return meta, ts
res = {}
for label, urls in json.loads(sys.argv[1]).items():
    meta, ts = {}, {}
    for u in urls:
        m, t = header(u); meta.update({k: v for k, v in m.items() if k not in meta}); ts.update(t)
    arch = meta.get('general.architecture')
    ne = meta.get(f'{arch}.expert_count') or 0
    nu = meta.get(f'{arch}.expert_used_count') or 0
    dense = exps = ple = 0.0; heads = {}
    for name, (dims, tt) in ts.items():
        n = 1
        for x in dims: n *= x
        b = n * BPW.get(tt, 16) / 8
        if name == 'output.weight' or (name == 'token_embd.weight' and 'output.weight' not in ts):
            heads[name] = [dims, tt, round(b / 1e6, 1)]
        elif name == 'token_embd.weight' or 'per_layer_token_embd' in name:
            ple += b
        elif '_exps' in name:
            exps += b
        else:
            dense += b
    active = dense + (exps * nu / ne if ne else 0)
    hb = sum(h[2] for h in heads.values()) * 1e6
    res[label] = {'arch': arch, 'experts': [ne, nu], 'head': heads, 'activeBodyMB': round(active / 1e6), 'headShare': round(hb / (hb + active), 3), 'inputOnlyMB': round(ple / 1e6)}
print(json.dumps(res, indent=1))

import json, struct, sys, urllib.request
sys.path.insert(0, 'tools')
from gguf_q6k import Reader
TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 20: 'IQ4_NL', 30: 'BF16'}
BPW = {'F32': 32, 'F16': 16, 'BF16': 16, 'Q8_0': 8.5, 'Q6_K': 6.5625, 'Q5_K': 5.5, 'Q5_0': 5.5, 'Q5_1': 6, 'Q4_K': 4.5, 'Q4_0': 4.5, 'Q4_1': 5, 'Q3_K': 3.4375, 'Q2_K': 2.625, 'IQ4_NL': 4.5}
def head(repo, f, n=16 << 20):
    req = urllib.request.Request(f'https://huggingface.co/{repo}/resolve/main/{f}', headers={'Range': f'bytes=0-{n - 1}'})
    buf = urllib.request.urlopen(req, timeout=60).read()
    r = Reader(buf); r.pos = 4; r.u32(); nt = r.u64(); nkv = r.u64()
    for _ in range(nkv):
        r.string(); r.value(r.u32())
    out = {}
    for _ in range(nt):
        name = r.string(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]; tt = r.u32(); r.u64()
        out[name] = (dims, TYPES.get(tt, tt))
    return out
res = {}
for repo, f in json.loads(sys.argv[1]):
    try:
        ts = head(repo, f)
    except Exception as e:
        res[f] = str(e); continue
    total = 0.0; heads = {}; ple = 0.0
    for name, (dims, tt) in ts.items():
        n = 1
        for x in dims: n *= x
        b = n * BPW.get(tt, 16) / 8
        if name in ('token_embd.weight', 'output.weight'):
            heads[name] = [dims, tt, round(b / 1e6, 1)]
        elif 'per_layer_token_embd' in name:
            ple += b
        else:
            total += b
    res[f] = {'heads': heads, 'bodyMB': round(total / 1e6, 1), 'pleMB': round(ple / 1e6, 1)}
print(json.dumps(res, indent=1))

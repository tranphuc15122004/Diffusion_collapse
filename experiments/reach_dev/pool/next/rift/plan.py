"""One cell contains all paired decoders. RIFT v1, immutable seed and arm schedule."""
import hashlib
import json
from pathlib import Path

MODELS = ('llada','dream')
SEEDS = {'A':(1402,), 'open':(1402,), 'Q':(909,1010), 'covtest':(404,505,606,707,808),
         'inftest':(404,505,606,707,808)}
ARMS = ('scout','light','fast','x16','prefix96','left','random','entropy','ig','kl','unfiltered','recover','mask','prefix77','delete','rift')
MAIN = ('scout','x16','prefix96','rift')
X16 = dict(gate='G1',rows=112,most=16,judge='conditions~+list:4',T=4.,beta=2.5,write='straight')
def hashed(x):
    return hashlib.sha256(str(x).encode()).hexdigest()
def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
def arms(level):
    return MAIN if level in ('open','inftest') else ARMS
def grid(data, mode):
    levels = ['A','open'] if mode in ('fast','smoke') else list(SEEDS)
    out = {}
    for d in levels:
        ids = sorted([r['id'] for r in data[d]],key=hashed)
        if mode=='smoke': ids=ids[:1]
        if mode=='fast': ids=ids[:32 if d=='A' else 3]
        out[d]=[(m,d,'paired',0,i) for i in ids for m in MODELS]
    return out

"""Secondary comparisons for complete rollout data. Excluding Nobel questions is exploratory."""
from pathlib import Path
from collections import Counter,defaultdict
import json
from .diagnostics import ARMS
from .compare import contrast,summary
from src.data_utils import load_frozen_dataset

ids=set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
items={i['id']:i for i in load_frozen_dataset('coverageqa',allowed_ids=ids)}
data=defaultdict(dict)
for p in Path('cells').glob('*.json'):
    r=json.loads(p.read_text())
    data[r['id'],r['seed']][r['arm']]=r
if len(data)!=60 or any(set(v)!=set(ARMS) for v in data.values()):
    raise ValueError('Incomplete')
out={}
for a in ARMS:
    out[a]={}
    for b in ['risk','det']:
        paired={k:contrast(x[a],x[b]) for k,x in sorted(data.items())}
        out[a][b]=summary(paired)
    def fmt(b,metric):
        s=out[a][b]['metrics'][metric]
        return [round(v,5) for v in [s['mean'],*s['ci95']]]
    print(a,fmt('risk','equal_hit'),fmt('det','accuracy'))
print('categories',Counter(i.get('category') for i in items.values()))
for flag in (False,True):
    qids={i for i,v in items.items() if ('nobel' in v['question'].lower())==flag}
    if not qids: continue
    for b in ('risk','v2','current'):
        y=summary({k:contrast(x['pac'],x[b]) for k,x in sorted(data.items()) if k[0] in qids})
        out['nobel_'+str(flag)+'_'+b]=y
        print('Nobel',flag,b,len(qids),*[round(y['metrics'][m]['mean'],5) for m in ['accuracy','recall8','equal_hit']])
for k,d in sorted(data.items()):
    diff=contrast(d['pac'],d['risk'])
    if abs(diff['equal_hit'])>=1 and k[1]==101:
        print(k,items[k[0]]['question'][:55], diff['equal_hit'],*[Counter(t[:24] for t in d[a]['texts']) for a in ['pac','risk']])
Path('secondary.json').write_text(json.dumps(out,indent=2,allow_nan=False))

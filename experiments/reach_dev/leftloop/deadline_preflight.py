"""Check both locked plans and completeness of cached reference prompts on Colab."""
from pathlib import Path
import json, collections
import torch
from .defer_majority import CODE
from .fused import unpack
root=Path('lf19')
mod=Path(__file__).parent
def read(p):return json.loads(p.read_text())
arms=read(mod/'targets_majority3.json')['arms']
assert arms==read(mod/'targets_deferred6.json')['arms']==read(root/'targets_majority404/config.json')['plan']['arms']
assert arms['DeferredLeft-M']==dict(majority=True,budget=.9,fused=unpack(CODE),early=.5,residual=.5,threshold=.5,deadline=7)
data=collections.defaultdict(dict)
refs=set(['det','egi','tlc10','pl15','m3','risk','leftFloor','LFstart2','LFrise','rcd05','v2','DeferredLeft','DeferredLeft-M'])
for folder in [Path('cells'),Path('round2/cells'),*root.glob('*/cells')]:
    for path in folder.glob('*.json'):
        if path.stem.split('_',2)[-1] not in refs:continue
        r=read(path)
        a=r['arm'];key=r['seed'],r['id']
        assert a not in data[key],(key,a)
        data[key][a]=r
qs=sorted(read(Path('configs/split_manifest.json'))['splits']['coverageqa']['dev_touched'])
for seed in [101,202,404,505,606,707]:
    missing=[]
    for q in qs:
        cell=data[seed,q]
        assert len({(r['revision'],r['item_seed'],r['gold_count'],r['nfe']) for r in cell.values()})==1
        missing.append(refs-set(cell))
    assert all(v==missing[0] for v in missing)
    print(seed,'missing',sorted(missing[0]))
    expected=set()
    if seed!=404:expected.add('DeferredLeft-M')
    if seed in (101,202,707):expected.add('DeferredLeft')
    if seed==707:expected.add('v2')
    assert missing[0]==expected
print('OK',len(qs),'prompts')

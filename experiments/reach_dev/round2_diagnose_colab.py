"""Check timing ablations on the fixed 60 DEV blocks and test the noise replication."""
import json, collections, statistics
from pathlib import Path
from math import comb
import numpy as np
def analyze2():
    base=Path('/content/pac18')
    raw=collections.defaultdict(dict)
    config=json.loads((base/'round2/config.json').read_text())
    for dn in ['cells','sweep18/cells','timed18/cells','round2/cells']:
        for p in (base/dn).glob('*.json'):
            r=json.loads(p.read_text())
            k=r['id'],r['seed']
            assert r['arm'] not in raw[k] and r['nfe']==32
            assert len(r['groups'])==len(r['texts'])==len(r['ids'])==8
            assert all(len(x)==64 and 126336 not in x for x in r['ids'])
            assert all(sorted(ls)==[t for t in range(1,33) for _ in [0,1]] for ls in r['order'])
            if dn.startswith('round2'):assert r['version']==config['version']
            raw[k][r['arm']]=r
    allq=sorted({k[0] for k in raw})
    assert len(allq)==30
    def hit(z):return [i for i in z['groups'] if i is not None]
    def U(z,m):
        return sum(1-comb(len(z)-v,m)/comb(len(z),m) for v in collections.Counter(z).values()) if m else 0.
    def row_delta(a,b):
        ha,hb=hit(a),hit(b)
        m=min(len(ha),len(hb))
        return np.array([(len(ha)-len(hb))/8,(len(set(ha))-len(set(hb)))/a['gold_count'],U(ha,m)-U(hb,m)])
    def firststop(ids):return next((i for i,t in enumerate(ids) if t in (126081,126348)),64)
    def countdiff(a,b):
        s=collections.Counter()
        for i in range(8):
            s['draws']+=1
            order=a['order'][i]; other=b['order'][i]
            changed=[pos for pos in range(64) if order[pos]!=other[pos]]
            s['order']+=bool(changed)
            s['pos0']+=order[0]!=other[0]
            s['after_stop_only']+=bool(changed) and min(changed)>max(firststop(a['ids'][i]),firststop(b['ids'][i]))
            s['text']+=a['texts'][i]!=b['texts'][i]
            x,y=a['groups'][i],b['groups'][i]
            s['label']+=x!=y
            s['rescued']+=x is not None and y is None
            s['lost']+=x is None and y is not None
        return s
    def describe(arms,seeds):
        keys=[(q,s) for q in allq for s in seeds]
        assert all(set(raw[k])>=set(arms) and len({(r['item_seed'],r['gold_count'],r['revision']) for r in raw[k].values()})==1 for k in keys)
        ref=['risk','rcd05','floorDelay','first4','det','v2']
        z={'arms':{},'pairs':{}}
        signs=np.random.default_rng(42).choice([-1,1],size=(10000,len(allq)))
        for name in arms:
            data=[raw[k][name] for k in keys]
            values={}
            for seed in seeds:
                rows=[r for r in data if r['seed']==seed]
                values[seed]=dict(acc=statistics.mean(len(hit(r))/8 for r in rows),rec=statistics.mean(len(set(hit(r)))/r['gold_count'] for r in rows),groups=statistics.mean(len(set(hit(r))) for r in rows))
            a=z['arms'][name]={'by_seed':values}
            a['pos0_mid']=statistics.mean(5<=o[0]<=8 for r in data for o in r['order'])
            a['avg_step0']=statistics.mean(o[0]-1 for r in data for o in r['order'])
            a['zero']=sum(not hit(r) for r in data)
            a['rep']=sum(len(hit(r))>=2 and len(set(hit(r)))==1 for r in data)
            a['multi']=sum(len(set(hit(r)))>=2 for r in data)
            fs=[x for r in data for x in r.get('floor_trace',[])]
            if fs:
                assert len(fs)==32*len(data)
                a['binding']=sum(t['binding'] for t in fs)/8/len(data)
                a['kl']=sum(t['kl'] for t in fs)/len(data)
                a['max_violation']=max(t['floor_violation'] for t in fs)
            z['pairs'][name]={}
            for b in ref:
                d=np.stack([np.mean([row_delta(raw[q,s][name],raw[q,s][b]) for s in seeds],0) for q in allq])
                changes=collections.Counter()
                for k in keys:changes.update(countdiff(raw[k][name],raw[k][b]))
                p=(1+(np.abs(signs@d)>=np.abs(d.sum(0))-1e-10).sum(0))/10001
                subset=sorted(range(len(allq)),key=lambda j:-abs(d[j,1]))[:4]
                z['pairs'][name][b]={'changes':changes,'wins':(d>1e-9).sum(0).tolist(),'losses':(d< -1e-9).sum(0).tolist(),'p':p.tolist(),'largest':{allq[j]:d[j].tolist() for j in subset}}
        return z
    v=describe(list(config['new'])+config['refs'],[101,202])
    for b,col in [('risk',2),('rcd05',1),('det',1),('floorDelay',1)]:
        lst=sorted(config['new'],key=lambda name:v['pairs'][name][b]['p'][col])
        mx=0
        for j,name in enumerate(lst):
            d=v['pairs'][name][b]
            mx=max(mx,min(1.,(len(lst)-j)*d['p'][col]))
            d['holm_'+('eq' if col==2 else 'rec')]=mx
    result={'dev':v}
    if json.loads((base/'round2/progress.json').read_text())['stage']=='COMPLETE':
        locked=json.loads((base/'round2/selection.json').read_text())['names']
        result['rep']=describe(list(dict.fromkeys(config['refs']+locked)),[404,505])
    (base/'diagnose2.json').write_text(json.dumps(result,allow_nan=False))
    print(list(result))
analyze2()

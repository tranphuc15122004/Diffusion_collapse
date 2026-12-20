"""DEV-only sensitivity analyses using previously generated Colab cells."""
from pathlib import Path
import collections, csv, json, math
import numpy as np
CROOT=Path('/content/pac18')
def calculate():
    data=collections.defaultdict(dict)
    for folder in ('cells','timed18/cells','sweep18/cells','round2/cells'):
        for file in (CROOT/folder).glob('*.json'):
            row=json.loads(file.read_text())
            key=row['id'],row['seed']
            assert row['arm'] not in data[key]
            assert row['nfe']==32 and len(row['groups'])==8
            data[key][row['arm']]=row
    pids=sorted({k[0] for k in data})
    assert len(pids)==30
    def hits(r):return [g for g in r['groups'] if g is not None]
    def rare(h,m):
        return sum(1-math.comb(len(h)-n,m)/math.comb(len(h),m) for n in collections.Counter(h).values()) if m else 0.
    def spread(h):
        return 1-sum(n*(n-1) for n in collections.Counter(h).values())/(len(h)*(len(h)-1))
    def estimates(d,cols):
        if not d:return {}
        z=np.stack([np.mean(d[k],axis=0) for k in sorted(d)])
        b=np.random.default_rng(42).integers(len(z),size=(5000,len(z)))
        ci=np.quantile(z[b].mean(axis=1),[.025,.975],axis=0)
        return dict(n=len(z),**{c:[z[:,i].mean(),*ci[:,i]] for i,c in enumerate(cols)})
    out={}
    for label,seeds in [('dev',[101,202]),('rep',[404,505]),('both',[101,202,404,505])]:
        arms=sorted(set.intersection(*(set(data[k,s]) for k in pids for s in seeds)))
        if not arms: continue
        out[label]={}
        for name in arms:
            levels=collections.defaultdict(list)
            for k in pids:
                xs=[hits(data[k,s][name]) for s in seeds]
                union=set().union(*map(set,xs))
                gold=data[k,seeds[0]][name]['gold_count']
                levels[k].append([len(union),len(union)/gold,len(union)-len(set(xs[0])),sum(len(t) for t in xs)/(len(xs)*8)])
            units=collections.defaultdict(list)
            for k in pids:
                for s in seeds:
                    row=data[k,s][name]
                    good=hits(row)
                    g=len(set(good))
                    units[k].append([len(good)/8,g/row['gold_count'],g,int(g>=2),int(g==1 and len(good)>=2),int(g==0)])
            out[label][name]={'macro':estimates(units,['acc','rec','groups','multi','repeat','zero']),'pool':estimates(levels,['groups','recall','extra_after_first_seed','accuracy']),'pairs':{}}
            for ref in ['det','risk','rcd05','v2','first4','floorDelay']:
                if ref not in arms: continue
                diffs=collections.defaultdict(list)
                joint=collections.defaultdict(list)
                combined=collections.defaultdict(list)
                for k in pids:
                    xx=[]; yy=[]
                    for s in seeds:
                        a,b=data[k,s][name],data[k,s][ref]
                        assert a['item_seed']==b['item_seed'] and a['gold_count']==b['gold_count']
                        x,y=hits(a),hits(b)
                        xx+=x; yy+=y
                        m=min(len(x),len(y))
                        dg=len(set(x))-len(set(y))
                        eq=rare(x,m)-rare(y,m)
                        diffs[k].append([(len(x)-len(y))/8,dg/a['gold_count'],dg,eq,eq/a['gold_count'],(dg-eq)/a['gold_count']])
                        if m>=2:joint[k].append([spread(x)-spread(y)])
                    m=min(len(xx),len(yy))
                    u=len(set(xx))-len(set(yy))
                    combined[k].append([u,u/a['gold_count'],rare(xx,m)-rare(yy,m)])
                obj=estimates(diffs,['acc','rec','groups','eq','rec_eq','rec_hits'])
                obj['pool']=estimates(combined,['groups','rec','eq'])
                obj['spread']=estimates(joint,['delta'])
                obj['common_blocks']=sum(len(row) for row in joint.values())
                obj['drop134']=estimates({k:v for k,v in diffs.items() if k!='covqa_134'},['acc','rec','groups','eq','rec_eq','rec_hits'])
                if name=='leftFloor':
                    obj['drop134_015']=estimates({k:v for k,v in diffs.items() if k not in ('covqa_134','covqa_015')},['acc','rec','groups','eq','rec_eq','rec_hits'])
                    for tag,lo,hi in [('small',1,5),('medium',6,15),('large',16,100000)]:
                        obj[tag]=estimates({k:v for k,v in diffs.items() if lo<=data[k,seeds[0]][name]['gold_count']<=hi},['acc','rec','groups','eq','rec_eq','rec_hits'])
                out[label][name]['pairs'][ref]=obj
    (CROOT/'cross_seed.json').write_text(json.dumps(out,allow_nan=False))
    print({k:len(x) for k,x in out.items()})
calculate()

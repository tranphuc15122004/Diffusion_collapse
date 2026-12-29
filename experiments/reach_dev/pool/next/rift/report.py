"""Mac only. Validate complete fast or full archive, then score all prompts. No model selection."""
import csv,json,tarfile,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from src.metrics.knowledge import match_coverageqa_group
from experiments.reach_dev.pool.qampari.questions import plain
from experiments.reach_dev.pool.m3lf.open_text import score
from . import checkpoint
from .bundle import files,sha
from .dataset import datasets
from .plan import grid,arms,MODELS,SEEDS

def load(path):
    manifest=files()['SHA256SUMS']
    with tarfile.open(path) as t:
        def get(name):return t.extractfile('ket_qua_rift/'+name).read()
        if get('SHA256SUMS')!=manifest or get('package.sha256').decode().strip()!=sha(manifest):
            raise ValueError('wrong package')
        st=json.loads(get('status.json'));mode=st['mode']
        if mode not in ('fast','full') or not st['complete'] or (mode=='full' and not st['full_complete']):
            raise ValueError('Only score complete fast or full runs')
        data=datasets()
        plan=grid(data,mode)
        want=set(sum(plan.values(),[]));seen=set();rows=[]
        for l in t.extractfile('ket_qua_rift/cells.jsonl'):
            if not l.endswith(b'\n'):continue
            r=json.loads(l);k=checkpoint.key(r)
            if k in seen:raise ValueError('duplicate cell')
            if k not in want:raise ValueError('unexpected cell or mixed fast/full results')
            seen.add(k);checkpoint.validate(r);rows.append(r)
        if seen!=want:raise ValueError('incomplete grid')
        sims=json.loads(get('sims.json')) if mode=='full' else {}
        if mode=='full' and len(sims)!=2000:raise ValueError('incomplete similarities')
    return mode,rows,sims,{d:{r['id']:r for r in data[d]} for d in plan}

def qa(g,d):
    if d=='covtest':
        def lookup(t):
            return match_coverageqa_group(t.strip(),g['answers'],g.get('category')) if t.strip() else None
    else:
        keys={plain(t):k for k,group in reversed(list(enumerate(g['answers']))) for t in group}
        def lookup(t):return keys.get(plain(t))
    lookup=lru_cache(None)(lookup)
    def groups(texts):return {lookup(t) for t in texts}-{None}
    def metrics(v):
        hits=[len(groups(ts)) for ts in v['drafts'].values()]
        a=np.mean([sum(lookup(t)!=None for t in ts)/8 for ts in v['drafts'].values()])
        pool=groups(v.get('pool',[]));kept=groups(v.get('kept',[]));n=len(g['answers'])
        return dict(acc=100*a,recall=100*np.mean(hits)/n,answers=np.mean(hits),any_hit=100*np.mean(np.array(hits)>0)),pool,kept
    return metrics

def paired(a,b,weights):
    diff=a-b
    delta=diff.mean(0)
    low,high=np.quantile(weights@diff,[.025,.975],axis=0)
    return list(zip(delta,low,high))

def analyze(mode,rows,sims,gold,out):
    out.mkdir(exist_ok=True,parents=True)
    summary=[];effects=[];discovery=[]
    for m in MODELS:
        for d in gold:
            R=sorted([r for r in rows if r['model']==m and r['data']==d],key=lambda r:r['id'])
            n=len(R)
            w=np.random.default_rng(0).multinomial(n,[1/n]*n,size=10000)/n
            closed=d not in ('open','inftest')
            table={a:[] for a in arms(d)};sets={a:[] for a in arms(d)}
            for r in R:
                if closed:measure=qa(gold[d][r['id']],d)
                for a,v in r['results'].items():
                    if closed:
                        val,pool,kept=measure(v)
                        sets[a].append((pool,kept,len(gold[d][r['id']]['answers'])))
                    elif d=='inftest':
                        vs=[]
                        for s,ts in v['drafts'].items():
                            mat=np.asarray(sims[f"{m}|inftest|{a}|{s}|{r['id']}"])
                            if mat.shape!=(8,8) or not np.isfinite(mat).all() or not np.allclose(mat,mat.T,atol=.0002):
                                raise ValueError('bad cosine matrix')
                            vs.append(score(ts,mat))
                        val={k:np.mean([u[k] for u in vs]) for k in ('svp','distinct','rep4','both_valid','words')}
                    else:
                        val={'distinct_strings':np.mean([len(set(ts)) for ts in v['drafts'].values()])}
                    table[a].append(dict(**val,seconds=v['seconds'],**v['cost'],tree=int(v['route']=='tree')))
            metrics=list(table['scout'][0])
            array={a:np.asarray([[v[k] for k in metrics] for v in vv]) for a,vv in table.items()}
            base=np.median([v['seconds'] for v in table['scout']])
            common=dict(model=m,data=d,n=n)
            for a,x in array.items():
                med=np.median([v['seconds'] for v in table[a]])
                summary.append(dict(**common,arm=a,median_seconds=med,speedup=base/med,**dict(zip(metrics,x.mean(0)))))
            pairs=[(a,'scout') for a in arms(d) if a!='scout']+[('rift','x16'),('rift','prefix96')]
            if closed:
                pairs+=[('rift','delete'),('rift','prefix77'),('rift','mask'),('mask','recover')]
                pairs+=[('recover',a) for a in ('prefix96','left','random','entropy','ig','kl','unfiltered')]
            for a,b in pairs:
                for k,(diff,lo,hi) in zip(metrics,paired(array[a],array[b],w)):
                    effects.append(dict(**common,arm=a,baseline=b,metric=k,delta=diff,low=lo,high=hi))
                if not closed or b=='scout':continue
                for j,stage in enumerate(('pool','kept')):
                    # Count all questions. A fallback contributes no tree candidates.
                    delta=[]
                    for u,v in zip(sets[a],sets[b]):
                        g,t,nref=u[j],v[j],u[2]
                        delta.append([100*len(g-t)/nref,100*len(t-g)/nref,100*(len(g)-len(t))/nref,
                                      len(g)-len(t),int(bool(g))-int(bool(t)),100*(min(8,len(g))-min(8,len(t)))/nref])
                    x=np.asarray(delta)
                    for k,(diff,lo,hi) in zip(('gain','loss','net','groups','any','oracle_R8'),paired(x,np.zeros_like(x),w)):
                        discovery.append(dict(**common,arm=a,baseline=b,stage=stage,metric=k,delta=diff,low=lo,high=hi))
    for tag,records in [('summary',summary),('paired',effects),('discovery',discovery)]:
        with (out/(tag+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            writer.writeheader();writer.writerows(records)
    print(mode,len(rows),'verified cells |',out)
    return summary,effects,discovery

def main(path):
    mode,rows,sims,gold=load(path)
    out=path.parent/('rift_'+mode+'_'+sha(path.read_bytes())[:10])
    analyze(mode,rows,sims,gold,out)
    (out/'input.sha256').write_text(sha(path.read_bytes())+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))

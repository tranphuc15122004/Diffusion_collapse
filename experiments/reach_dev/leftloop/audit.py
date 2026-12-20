"""Colab paired audit. Intersect complete prompt blocks before averaging across sampling seeds."""
from pathlib import Path
from collections import defaultdict,Counter
from math import comb
import json,numpy as np,hashlib,tarfile,csv,os

def audit_lf(preview=False):
    base=Path('/content/pac18')
    root=base/'lf19'
    plan=json.loads((root/'plan.json').read_text())
    if os.environ.get('LF_AUDIT_PHASE'):
        plan=json.loads((root/os.environ['LF_AUDIT_PHASE']/'config.json').read_text())['plan']
    if preview:
        assert plan['phase']=='fresh'
        plan.update(references=['det','pl15','egi','tlc10'],supplementary=['m3','risk','leftFloor','rcd05'])
    targets=plan['phase'].startswith('targets')
    paper=preview or plan['phase']=='baselines' or targets
    phase=plan['phase'] if targets else 'preview' if preview else 'paper' if paper else plan['phase']
    # Running from colab exec leaves the parent process untouched.
    out=root/phase/'analysis'
    out.mkdir(exist_ok=True,parents=True)
    prompts=sorted(json.loads((base/'configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    assert len(prompts)==30
    data=defaultdict(dict)
    names=list(dict.fromkeys(['rcd05','leftFloor','det','risk']+list(plan['arms'])))
    definitions={}
    for d in [base/'cells',base/'round2/cells',*sorted(root.glob('*/cells'))]:
        if d.parent.parent==root:
            cf=json.loads((d.parent/'config.json').read_text())
            for name,h in cf['plan']['arms'].items():
                if name in definitions:assert h==definitions[name]
                definitions[name]=h
        for path in sorted(d.glob('*.json')):
            r=json.loads(path.read_text())
            a=r['arm']; key=r['id'],r['seed']
            if d.parent.parent==root:
                assert r['ver'] in {cf['ver'],*(z[2] for z in cf.get('segments',[]))} and r['spec']==definitions[a]
            if a in data[key]:raise RuntimeError(('duplicate',key,a))
            data[key][a]=r
    groups={'current':(names,plan['seeds'])}
    refs=['rcd05','leftFloor','det','risk']
    if targets:
        plan['references']=['det','egi','tlc10']
        refs=plan['references']+['LFstart2','LFrise']+plan.get('partners',[])
        if phase.startswith('targets_adaptive') or phase in ('targets_fused3','targets_majority3','targets_deferred6'):
            refs+=['pl15','m3','risk','leftFloor']
        if phase.startswith('targets_adaptive') and not phase.endswith('6all'):
            refs+=['DeferredLeft','DeferredLeft-M']
        if phase in ('targets_adaptive2','targets_adaptive3'):
            refs+=['ASMass']
        if phase=='targets_adaptive3':
            refs+=['EOSDriftWide']
        if phase.startswith('targets_adaptive') and phase[16:].isdigit() and int(phase[16:])>=4:
            refs+=['ASMass','EOSDriftWide','SpreadFlatDrift']
        if phase=='targets_adaptive5':
            refs+=['Prior381','Prox381']
        if phase.startswith('targets_adaptive') and phase[16:].isdigit() and int(phase[16:])>=7:
            refs+=['Mid561','Prox381','Wide75','Tilt70']
        if phase.startswith('targets_adaptive') and phase[16:].isdigit() and int(phase[16:])>=10:
            refs+=['Hist6','Distinct90','Flat6','ExactStable8','BinStable50']
        if phase.startswith('targets_adaptive') and phase[16:].isdigit() and int(phase[16:])>=12:
            refs+=['GuardFloor','PersistTail','CondLate']
        if phase=='targets_majority3':
            refs+=['DeferredLeft']
        contenders=[a for a,h in plan['arms'].items() if h is not None and a not in refs]
        contenders+=plan.get('also_compare',[])
        assert len(contenders)==len(set(contenders))
        groups={'current':(refs+contenders,plan['seeds'])}
        if phase=='targets5':
            prev=[]
            for p in ['targets','targets2','targets3','targets4']:
                prev.extend(json.loads((root/p/'config.json').read_text())['plan']['arms'])
            groups['previous']=(refs+prev,[404])
        for tag,seeds in plan.get('aggregate',{}).items():
            groups[tag]=(refs+contenders,seeds)
    elif paper:
        refs=plan['references']+plan['supplementary']
        locked=[plan['primary'],*plan['secondary']]
        def arms_of(p):
            return list(json.loads((root/p/'config.json').read_text())['plan']['arms'])
        groups={
            'screen':(refs+arms_of('explore')+arms_of('refine'),[101,202]),
            'replicate':(refs+arms_of('replicate'),[404,505]),
            'fresh':(refs+locked,[606,707]),
            'after_screen':(refs+locked,[404,505,606,707]),
            'all':(refs+locked,[101,202,404,505,606,707])}
        if preview:groups={'screen':groups['screen']}
    elif phase!='explore':
        focus=[a for a in names if a not in ('rcd05','leftFloor','det','risk')]
        for label,seeds in [('history',[101,202,404,505]),('all',[101,202,404,505,606,707])]:
            shared=[a for a in names if all(a in data[q,s] for q in prompts for s in seeds)]
            if set(focus)&set(shared) and 'rcd05' in shared:groups[label]=(shared,seeds)
    def hits(r):return [g for g in r['groups'] if g is not None]
    def U(h,m):return sum(1-comb(len(h)-v,m)/comb(len(h),m) for v in Counter(h).values()) if m>0 else 0.
    def dispersion(h):
        return 1-sum(v*(v-1) for v in Counter(h).values())/(len(h)*(len(h)-1))
    def row(r):
        h=hits(r); g=len(set(h))
        return np.asarray([len(h)/8,g/r['gold_count'],g,float(g>=2),float(len(h)>=2 and g==1),float(g==0)])
    def contrast(a,b):
        x,y=hits(a),hits(b); m=min(len(x),len(y))
        eq=U(x,m)-U(y,m)
        da,dr,dg=(row(a)-row(b))[:3]
        rec_eq=eq/a['gold_count']
        return np.asarray([da,dr,eq,dg,rec_eq,dr-rec_eq,float(m>=2)])
    def compare(arms,seeds):
        ps=[q for q in prompts if all(set(data[q,s])>=set(arms) for s in seeds)]
        if not ps:return None
        keys=[(q,s) for q in ps for s in seeds]
        n=len(ps)
        for k in keys:
            rs=[data[k][a] for a in arms]
            assert len({(r['revision'],r['item_seed'],r['gold_count']) for r in rs})==1
            for r in rs:
                assert r['nfe']==32 and len(r['texts'])==len(r['order'])==len(r['ids'])==len(r['groups'])==8
                assert all(len(x)==64 and 126336 not in x for x in r['ids'])
                assert all(sorted(o)==[i for i in range(1,33) for _ in (1,2)] for o in r['order'])
        boot=np.random.default_rng(42).integers(n,size=(5000,n))
        signs=np.random.default_rng(42).choice([-1,1],size=(10000,n))
        def agg(x):return x.reshape(n,len(seeds),-1).mean(1)
        def summary(x,nms):
            m=x.mean(0)
            ci=np.quantile(x[boot].mean(1),[.025,.975],axis=0)
            return {k:[m[i],*ci[:,i]] for i,k in enumerate(nms)}
        result={'n':n,'seeds':seeds,'arms':{},'pairs':{}}
        for a in arms:
            rows=[data[k][a] for k in keys]
            vals=np.stack([row(r) for r in rows])
            scores=summary(agg(vals),['acc','rec','groups','multi','repeats','zero'])
            scores['per_seed']={s:vals[j::len(seeds),:3].mean(0).tolist() for j,s in enumerate(seeds)}
            tr=[r['lf_trace'] for r in rows if 'lf_trace' in r]
            if tr:
                v=np.asarray(tr)
                scores['telemetry']={'bind_steps':float(v[:,:,0].sum(1).mean()/8),'kl':float(v[:,:,1].sum(1).mean()),'exp_rbar':float(v[:,:,3].sum(1).mean()),'violation':float(v[:,:,4].max())}
                if 'stability_trace' in rows[0]:
                    stability=np.array([r['stability_trace'] for r in rows])
                    assert stability.shape==(len(rows),32,3)
                    scores['stability']={'steps':stability.mean(0).tolist(),'first_window':stability[:,1:4].mean((0,1)).tolist()}
            elif 'action_trace' in rows[0]:
                v=np.array([r['action_trace'] for r in rows])
                assert v.shape==(len(rows),32,8,8) and np.isfinite(v).all()
                assert v[:,:,:,1].sum(axis=1).max()<=1
                assert v[:,:,:,5].max()<=rows[0]['spec']['budget']+1e-8 and v[:,:,:,6].max()<1e-6
                fired=v[:,:,:,1].sum(1)>0
                nbad={field:sum(not fired[i,j] and value!=data[k]['det'][field][j]
                    for i,k in enumerate(keys) for j,value in enumerate(rows[i][field])) for field in ['order','ids','texts','groups']}
                scores['actions']={'fired':int(fired.sum()),'draws':int(fired.size),'changes_without_action':nbad,
                    'max_error':float(v[:,:,:,6].max()),'departure_max':float(v[:,:,:,5].max()),
                    'mean_step':v.mean((0,2)).tolist()}
                assert not any(nbad.values()),nbad
            elif 'replay' in rows[0]:
                f=np.array([r['replay']['times'] for r in rows])
                assert f.shape==(len(rows),8) and f.min()>=-1 and f.max()<rows[0]['spec'].get('horizon',8)
                assert all(max(r['replay']['budget_used'])<=r['spec']['budget']+1e-8 for r in rows)
                scores['actions']={'fired':int((f>=0).sum()),'draws':int(f.size),
                    'max_error':max(r['replay']['solver_gap'] for r in rows)}
            elif rows[0].get('floor_trace'):
                scores['telemetry']={'kl':float(np.mean([sum(t['kl'] for t in r['floor_trace']) for r in rows]))}
            scores['first_step']=float(np.mean([o[0]-1 for r in rows for o in r['order']]))
            result['arms'][a]=scores
            result['pairs'][a]={}
            if paper and a in refs and a not in ('leftFloor','LFstart2','LFrise'):continue
            for b in refs:
                if b not in arms:continue
                diff=np.stack([contrast(data[k][a],data[k][b]) for k in keys])
                mat=agg(diff)
                z=summary(mat,['acc','rec','eq','groups','eq_rec','yield_rec','informative'])
                z['by_seed']={s:diff[j::len(seeds),:3].mean(0).tolist() for j,s in enumerate(seeds)}
                z['wins']=(mat[:,:3]>1e-9).sum(0).tolist()
                z['losses']=(mat[:,:3]<-1e-9).sum(0).tolist()
                z['p']=((1+(np.abs(signs@mat[:,:3])>=np.abs(mat[:,:3].sum(0))-1e-11).sum(0))/10001).tolist()
                z['per_prompt']={q:mat[j].tolist() for j,q in enumerate(ps)}
                for tag,keep in [('large',lambda q:data[q,seeds[0]]['det']['gold_count']>15),
                                ('small',lambda q:data[q,seeds[0]]['det']['gold_count']<=5),
                                ('medium',lambda q:5<data[q,seeds[0]]['det']['gold_count']<=15),
                                ('other28',lambda q:q not in ('covqa_134','covqa_015')),
                                ('smallmid',lambda q:data[q,seeds[0]]['det']['gold_count']<=15)]:
                    ix=[j for j,q in enumerate(ps) if keep(q)]
                    if ix:z[tag]=[len(ix),*mat[ix,:3].mean(0).tolist()]
                if n>1:
                    loo=(mat.sum(0)-mat)/(n-1)
                    z['loo_min']=loo.min(0)[:3].tolist()
                z['changes']={k:sum(i!=j for key in keys for i,j in zip(data[key][a][k],data[key][b][k])) for k in ['order','texts','groups']}
                if paper or b=='rcd05':
                    valid=defaultdict(list)
                    pooled=[]
                    rescued=lost=0
                    for q in ps:
                        X=[];Y=[]
                        for s in seeds:
                            A=data[q,s][a];B=data[q,s][b]
                            Xs,Ys=hits(A),hits(B)
                            X.extend(Xs);Y.extend(Ys)
                            rescued+=sum(x is not None and y is None for x,y in zip(A['groups'],B['groups']))
                            lost+=sum(x is None and y is not None for x,y in zip(A['groups'],B['groups']))
                            if min(len(Xs),len(Ys))>=2:valid[q].append(dispersion(Xs)-dispersion(Ys))
                        m=min(len(X),len(Y))
                        pooled.append([len(set(X))-len(set(Y)),U(X,m)-U(Y,m)])
                    z['pooled']=summary(np.array(pooled),['groups','eq'])
                    z['rescued']=rescued;z['lost']=lost
                    common=np.array([np.mean(r) for r in valid.values()])
                    if len(common):
                        draw=np.random.default_rng(42).integers(len(common),size=(5000,len(common)))
                        z['spread']=[len(common),sum(map(len,valid.values())),float(common.mean()),*np.quantile(common[draw].mean(1),[.025,.975]).tolist()]
                z['triple']=bool(np.all(mat[:,:3].mean(0)>1e-10))
                result['pairs'][a][b]=z
        candidates=[a for a in arms if a not in refs]
        for b in (refs if paper else ['rcd05']):
            for j in range(3):
                prior=0
                for ix,a in enumerate(sorted(candidates,key=lambda a:result['pairs'][a][b]['p'][j])):
                    z=result['pairs'][a][b]
                    prior=max(prior,min(1.,(len(candidates)-ix)*z['p'][j]))
                    z.setdefault('holm',[]).append(prior)
        return result
    result={}
    for label,(arms,seeds) in groups.items():
        x=compare(arms,seeds)
        if x is not None:result[label]=x
    if paper:
        assert set(result)==set(groups) and all(x['n']==30 for x in result.values())
        write_paper(out,result,plan['references'])
        if targets:
            write_goals(out,result)
            if plan.get('partners'):write_partners(out,result,plan)
    elif 'current' not in result or result['current']['n']<len(prompts):
        first=compare(names,plan['seeds'][:1])
        assert first is not None
        result['first_only']=first
    if phase=='fresh' and result.get('current',{}).get('n')==30:
        sanity={}
        for s in [101,202,404,505]:
            for a,b in [('LFready','LFearly'),('LFstart1','LFearly'),('LFstart2','LFstart1')]:
                sanity[f'{s}_{a}_{b}']={field:sum(x!=y for q in prompts for x,y in zip(data[q,s][a][field],data[q,s][b][field])) for field in ('order','texts','groups')}
        (out/'sensitivity.json').write_text(json.dumps(sanity))
        result['after_screen']=compare(names,[404,505,606,707])
    (out/'audit.json').write_text(json.dumps(result,allow_nan=False))
    if not paper:write_internal(out,result)
    if phase=='fresh' and 'after_screen' in result:audit_lf(preview=True)
    with tarfile.open(base/'lf_audit.tar.gz','w:gz') as bundle:
        bundle.add(out,arcname=phase)
        if phase=='fresh' and 'after_screen' in result:bundle.add(root/'preview/analysis',arcname='preview')
    print(phase,{k:(v['n'],len(v['arms'])) for k,v in result.items()})

def write_internal(out,result):
    with (out/'summary.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('set arm n Acc Recall Groups dAcc_pp dRecall_pp dEH triple EH_large dRecall_without_two_pp repeat_pct KL'.split())
        for label,x in result.items():
            for a,y in sorted(x['arms'].items(),key=lambda i:-i[1]['rec'][0]):
                v=x['pairs'][a]['rcd05']
                def rnd(t):return round(t,4)
                w.writerow([label,a,x['n'],rnd(100*y['acc'][0]),rnd(100*y['rec'][0]),rnd(y['groups'][0]),rnd(100*v['acc'][0]),rnd(100*v['rec'][0]),rnd(v['eq'][0]),v['triple'],rnd(v.get('large',[0]*4)[3]),rnd(100*v.get('other28',[0]*4)[2]),rnd(100*y['repeats'][0]),y.get('telemetry',{}).get('kl','')])
def write_paper(out,result,refs):
    def rounded(seq):return [round(float(t),5) for t in seq]
    def scaled(seq):return rounded([100*seq[0],100*seq[1],seq[2]])
    with (out/'summary.csv').open('w') as f,(out/'pairs.csv').open('w') as g,(out/'seeds.csv').open('w') as h:
        w,p,s=csv.writer(f),csv.writer(g),csv.writer(h)
        w.writerow('set arm n seeds Acc_pct Recall_pct groups multi_pct repeat_pct zero_pct'.split()+
                   ['dEH_'+b for b in refs]+['A3','higher_recall_all','higher_all_three_count'])
        p.writerow('set arm ref dAcc_pp lo hi dRecall_pp lo hi dEH lo hi triple prompts_m2 cells_m2 dispersion dEqualRecall_pp dYieldRecall_pp EH_wins EH_losses EH_large'.split())
        s.writerow('set arm ref seed dAcc_pp dRecall_pp dEH triple'.split())
        for label,x in result.items():
            for a,y in sorted(x['arms'].items(),key=lambda i:-i[1]['rec'][0]):
                v=x['pairs'][a]
                line=[label,a,x['n'],len(x['seeds'])]+scaled([y[k][0] for k in ('acc','rec','groups')])+rounded([100*y[k][0] for k in ('multi','repeats','zero')])
                if v:
                    line+=rounded([v[b]['eq'][0] for b in refs])
                    line+=[v['det']['acc'][1]>=-.03 and v['det']['rec'][0]>0,all(v[b]['rec'][0]>0 for b in refs),sum(v[b]['triple'] for b in refs)]
                else:line+=['']*(len(refs)+3)
                w.writerow(line)
                for b,z in v.items():
                    p.writerow([label,a,b]+rounded([100*u for key in ('acc','rec') for u in z[key]]+z['eq'])+
                               [z['triple'],*z['spread'][:2]]+rounded([z['spread'][2],100*z['eq_rec'][0],100*z['yield_rec'][0]])+
                               [z['wins'][2],z['losses'][2],round(z['large'][3],5)])
                    for seed,delta in z['by_seed'].items():
                        s.writerow([label,a,b,seed]+scaled(delta)+[min(delta)>1e-10])
def write_goals(out,result):
    with (out/'goals.csv').open('w') as fp:
        w=csv.writer(fp)
        w.writerow('set arm acc recall groups dAcc_Det loAcc_Det A3 dEH_EGI dRec_TLC10 PASS dEH_large dRec_without_two EH_positive_seeds Rec_positive_seeds step0 binding KLfloor'.split())
        for label,x in result.items():
            for a,y in sorted(x['arms'].items(),key=lambda i:-i[1]['rec'][0]):
                v=x['pairs'][a]
                def fmt(seq):return [round(float(z),5) for z in seq]
                line=[label,a]+fmt([100*y['acc'][0],100*y['rec'][0],y['groups'][0]])
                if v:
                    d,e,t=v['det'],v['egi'],v['tlc10']
                    ok=d['acc'][1]>=-.03 and d['rec'][0]>0
                    passed=ok and e['eq'][0]>1e-10 and t['rec'][0]>1e-10
                    z=y.get('telemetry',{})
                    assert z.get('violation',0.)<=1e-6
                    line+=fmt([100*d['acc'][0],100*d['acc'][1]])+[ok]+fmt([e['eq'][0],100*t['rec'][0]])+[passed]
                    line+=fmt([e['large'][3],100*t['other28'][2]])+[sum(r[2]>1e-10 for r in e['by_seed'].values()),sum(r[1]>1e-10 for r in t['by_seed'].values())]
                    line+=fmt([y['first_step']])+[round(float(z[k]),5) if k in z else '' for k in ('bind_steps','kl')]
                else:line+=['']*13
                w.writerow(line)
def write_partners(out,result,plan):
    with (out/'partners.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('set arm Acc Recall dAcc_rcd05 dRec_rcd05 dEH_rcd05 dAcc_v2 dRec_v2 dEH_v2 triple_both dEH_egi dRec_tlc10 loAcc_det gate'.split())
        for label,x in result.items():
            for a,v in x['pairs'].items():
                if not v:continue
                y=x['arms'][a]
                def fmt(seq):return [round(float(z),5) for z in seq]
                cols=[100*y['acc'][0],100*y['rec'][0]]
                for b in ['rcd05','v2']:
                    cols.extend([100*v[b]['acc'][0],100*v[b]['rec'][0],v[b]['eq'][0]])
                gate=v['det']['acc'][1]>=-.03 and v['det']['rec'][0]>0 and v['egi']['eq'][0]>1e-10 and v['tlc10']['rec'][0]>1e-10
                w.writerow([label,a,*fmt(cols),v['rcd05']['triple'] and v['v2']['triple'],
                            *fmt([v['egi']['eq'][0],100*v['tlc10']['rec'][0],100*v['det']['acc'][1]]),gate])
audit_lf()

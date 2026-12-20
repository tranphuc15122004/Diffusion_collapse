"""Write matched DEV comparisons for candidates AND references (Colab CPU)."""
from .adaptive_screen import save,read,enc,archive
from .fused_metrics import metrics,draws,groups
import numpy as np
import sys
from pathlib import Path
from collections import defaultdict
from itertools import combinations
from math import comb

def excess(groups,times,m):
    """Split expected duplicate hits after rarefaction across exchangeable pairs."""
    h=int((groups>=0).sum())
    res=np.zeros(4)
    if m<2:return res
    for g in np.unique(groups[groups>=0]):
        idx=np.flatnonzero(groups==g)
        c=len(idx)
        if c<2:continue
        loss=m*c/h-(1-comb(h-c,m)/comb(h,m))
        for i,j in combinations(idx,2):
            u,v=times[i],times[j]
            bucket=0 if u==v==-1 else 1 if min(u,v)<0 else 2 if u==v else 3
            res[bucket]+=loss/comb(c,2)
    return res

def matching_pairs(groups,m):
    """Expected number of equal pairs among m subsampled correct draws."""
    if m<2:return 0.
    _,counts=np.unique(groups[groups>=0],return_counts=True)
    return comb(m,2)*sum(comb(int(c),2) for c in counts)/comb(int(counts.sum()),2)
root=Path('lf19')
last=int(sys.argv[1]) if len(sys.argv)>1 else 3
out=Path('adaptive_report' if last==3 else f'clock_report{last}');out.mkdir(exist_ok=True)
seedset={'screen404':[404],'new505':[505],'new606':[606],'current':[505,606],'three':[404,505,606]}
baseline=['det','pl15','m3','risk','egi','tlc10','rcd05','v2','leftFloor','LFstart2','LFrise','DeferredLeft','DeferredLeft-M']
audit={}
for j in range(1,last+1):
    path=root/('targets_adaptive'+str(j))
    if j==9 and not (path/'progress.json').exists():
        assert path.name in read(root/'targets_adaptive8/config.json')['plan']['sources']
        continue
    assert read(path/'progress.json')['state']=='DONE'
    result=read(path/'analysis/audit.json')
    for name in read(path/'config.json')['plan']['arms']:audit[name]=result
names=baseline+list(audit)
prompts=sorted(read(Path('configs/split_manifest.json'))['splits']['coverageqa']['dev_touched'])
data=defaultdict(dict)
for folder in [Path('cells'),Path('round2/cells'),*root.glob('*/cells')]:
    for file in folder.glob('*.json'):
        if not file.name.startswith(('404_','505_','606_')):continue
        r=read(file);name=r['arm']
        if name not in names:continue
        k=r['seed'],r['id']
        assert name not in data[k]
        data[k][name]=r
lines=[];diagnostics=[];prompt_rows=[];redundancy=[];token_rows=[]
for label,seeds in seedset.items():
    for a in names:
        v=[];strata=[];duplicates=[];token_blocks=[]
        for q in prompts:
            vv=[]
            for s in seeds:
                z=data[s,q];r=z[a];gold=r['gold_count']
                assert all(z[n]['nfe']==32 and z[n]['gold_count']==gold and z[n]['item_seed']==r['item_seed'] for n in names)
                g=enc(r['groups'])
                h={n:enc(z[n]['groups']) for n in ['det','egi','tlc10','rcd05','v2']}
                y=metrics(g[None,:],h['egi'],h['det'])[0]
                p=metrics(g[None,:],h['rcd05'],h['v2'])[0]
                if last>=4:
                    m=min(int(y[0]),int((h['egi']>=0).sum()))
                    strata.append((m,y[2]))
                    assert m>1 or abs(y[2])<1e-10
                    if last>=7:
                        def first_token(row,hit):
                            return np.where(hit>=0,np.asarray(row['ids'])[:,0],-1)
                        ga=first_token(r,g)
                        gb=first_token(z['egi'],h['egi'])
                        token_eh=metrics(ga[None],gb,gb)[0,2]
                        # Exact telescoping decomposition of the same matched contrast.
                        token_blocks.append([token_eh,y[2]-token_eh,y[2],
                            len(set(np.asarray(r['ids'])[:,0])),groups(ga),y[1]])
                    if a in audit:
                        own=excess(g,r['replay']['times'],m)
                        other=excess(h['egi'],[-1]*8,m).sum()
                        assert np.isclose(other-own.sum(),y[2])
                        own_pairs=matching_pairs(g,m);other_pairs=matching_pairs(h['egi'],m)
                        assert own_pairs>=own.sum()-1e-10 and other_pairs>=other-1e-10
                        if m<=2:assert np.isclose(other_pairs-own_pairs,y[2])
                        duplicates.append(np.r_[own,other,own_pairs,other_pairs])
                vv.append([12.5*y[0],100*y[1]/gold,y[1],12.5*(y[0]-(h['det']>=0).sum()),100*(y[1]-groups(h['det']))/gold,
                  100*(y[1]-groups(h['tlc10']))/gold,y[2],y[3],p[2],p[3],100*(y[0]>=2 and y[1]==1)])
            v.append(np.mean(vv,axis=0))
        v=np.array(v);u=v.mean(0);lo,hi=np.quantile(v[draws].mean(1),[.025,.975],axis=0)
        if last>=4:
            if token_blocks:
                t=np.array(token_blocks)
                eq,correction,full,types,hit_types,ng=t.mean(0)
                assert np.isclose(eq+correction,u[6]) and np.isclose(full,u[6])
                token_rows.append(dict(split=label,arm=a,allFirstTypes=types,correctFirstTypes=hit_types,
                         correctGroups=ng,tokenEH=eq,groupMinusToken=correction,groupEH=full,
                         differingBlocks=int((np.abs(t[:,1])>1e-8).sum()),blocks=len(t)))
            if duplicates:
                u0,u1,u2,u3,egi,pairs,ref_pairs=np.mean(duplicates,axis=0)
                total=u0+u1+u2+u3
                redundancy.append(dict(split=label,arm=a,noAction=u0,oneAction=u1,sameTime=u2,
                                differentTime=u3,allDuplicates=total,egiDuplicates=egi,eh=egi-total,
                                pairs=pairs,egiPairs=ref_pairs,pairGain=ref_pairs-pairs,
                                higherOrder=(pairs-total)-(ref_pairs-egi)))
            m,eq=np.array(strata).T
            c1=eq[(m>=2)&(m<=4)].sum()/len(m)
            c2=eq[m>=5].sum()/len(m)
            assert np.isclose(c1+c2,u[6])
            loo=(v.sum(0)-v)/29
            diagnostics.append(dict(split=label,arm=a,blocks=len(m),noContrast=int((m<=1).sum()),
                eh2to4=c1,eh5plus=c2,positive=int((v[:,6]>1e-10).sum()),negative=int((v[:,6]<-1e-10).sum()),
                loDropEH=loo[:,6].min(),hiDropEH=loo[:,6].max(),loDropRec=loo[:,5].min(),
                worstEH=prompts[v[:,6].argmin()],bestEH=prompts[v[:,6].argmax()],
                worstAcc=prompts[v[:,3].argmin()],bestAcc=prompts[v[:,3].argmax()]))
            for q,row in zip(prompts,v):
                prompt_rows.append(dict(split=label,arm=a,prompt=q,acc=row[0],recall=row[1],
                    dAcc_det=row[3],dRec_tlc10=row[5],dEH_egi=row[6]))
        if a in audit:
            chk=audit[a][label]['pairs'][a]
            assert np.allclose([u[3],lo[3],u[5],u[6],u[8],u[9]],[100*chk['det']['acc'][0],100*chk['det']['acc'][1],100*chk['tlc10']['rec'][0],chk['egi']['eq'][0],chk['rcd05']['eq'][0],chk['v2']['eq'][0]])
        passed=lo[3]>=-3 and u[4]>1e-10
        lines.append(dict(split=label,arm=a,accuracy=u[0],recall=u[1],groups=u[2],dAcc_det=u[3],loAcc_det=lo[3],hiAcc_det=hi[3],dRec_det=u[4],
            A3=passed,dRec_tlc10=u[5],loRec_tlc10=lo[5],hiRec_tlc10=hi[5],dEH_egi=u[6],loEH_egi=lo[6],hiEH_egi=hi[6],
            dEH_det=u[7],dEH_rcd05=u[8],dEH_v2=u[9],repeat_percent=u[10],gate=passed and min(u[5],u[6])>1e-10))
save(out/'all.csv',lines);save(out/'three.csv',[r for r in lines if r['split']=='three'])
if diagnostics:
    save(out/'diagnostics.csv',diagnostics);save(out/'prompts.csv',prompt_rows)
    save(out/'duplicates.csv',redundancy)
if token_rows:save(out/'tokens.csv',token_rows)
archive(out)
print('Verified',len(names),'arms',len(lines),'rows',len(audit),'candidates')

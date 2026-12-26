exec(open('gates.py').read().split("def show")[0]); 
rows=pickle.load(open('rows.pkl','rb')); by=collections.defaultdict(list)
for r in rows: by[r['q']].append(r)
split={q:('dev' if q in man['dev_touched'] else 'val') for q in qs}
ymode=np.array([float(max(by[q],key=lambda r:r['w'])['lab'] or 0) for q in qs]); mass0=np.array([sum(np.exp(r['lp0']) for r in by[q]) for q in qs])
yn=np.array([sum(r['w']*float(r['lab'] or 0) for r in by[q] if not r['mode'])/max(sum(r['w'] for r in by[q] if not r['mode']),1e-9) for q in qs])
def show(n,m):
    d=m-base; ix=rng.integers(0,50,(3000,50)); lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5],axis=0)
    print(f'{n:34s} acc {m[:,0].mean():.1f} groups {m[:,1].mean():.2f} | dAcc {d[:,0].mean():+.1f} [{lo[0]:+.1f},{hi[0]:+.1f}] dGrp {d[:,1].mean():+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}]')
show('host',base); show('HNR',full)
show('oracle: mode correct',np.where((ymode>=.5)[:,None],full,base)); print('  n',(ymode>=.5).sum())
from scipy.stats import spearmanr
for sp in ('dev','val'):
    k=np.array([split[q]==sp for q in qs])&np.array([len(by[q])>1 for q in qs]); print(' mass0 rho',sp,k.sum(),'%.2f p=%.3f'%spearmanr(mass0[k],yn[k]),'| with mode-correct %.2f p=%.3f'%spearmanr(mass0[k],ymode[k]))
dA=full[:,0]-base[:,0]; print(' mass0 vs per-question dAcc of HNR: rho %.2f p=%.3f'%spearmanr(mass0,dA), '| ymode vs dAcc %.2f'%spearmanr(ymode,dA)[0])
# threshold chosen on the other questions (leave one out): median of the rest
loo=np.array([mass0[i]>=np.median(np.delete(mass0,i)) for i in range(50)]); show('mass0 >= median (LOO)',np.where(loo[:,None],full,base))
same=[np.where((rng.permutation(loo))[:,None],full,base) for _ in range(300)]; g=np.array([m.mean(0) for m in same]); print('  random gate at same rate: acc %.1f (sd %.1f) groups %.2f (sd %.2f)'%(g[:,0].mean(),g[:,0].std(),g[:,1].mean(),g[:,1].std()))
# noisy knowledge signal: how good must it be?
for auc in (.6,.7,.8,.9):
    d=norm.ppf(auc)*2**.5; P=[]
    for thr in (-1,-.5,0,.5,1):
        P.append(np.mean([np.where((((ymode>=.5)*d+rng.standard_normal(50)-d/2)>=thr)[:,None],full,base).mean(0) for _ in range(300)],axis=0))
    print(f'  knowledge AUC {auc}: '+' '.join(f'{a:.1f}/{g:.2f}' for a,g in P))

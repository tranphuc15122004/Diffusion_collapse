exec(open('ceiling2.py').read().split("b=sim(0)")[0])
# gate types without any verifier: relative (rho*max), absolute mass in the draw's own law, stop-repeat rules
def simg(rule,R=40,g=G):
    out=[]
    for q,laws in cells:
        for _ in range(R):
            cnt=collections.Counter(); hits=0; got=set()
            for ids,p in laws:
                ok=rule(p); w=p*ok*np.exp(-g*np.array([cnt[t] for t in ids])/T)
                i=rng.choice(len(ids),p=w/w.sum()); t=ids[i]; cnt[t]+=1; y=Y.get((q,t),0); hits+=y
                if y>=.5: got.add(t)
            out.append((q,hits/8*100,len(got)))
    a=collections.defaultdict(list)
    for q,x,y in out: a[q].append((x,y))
    return np.array([np.mean(a[q],axis=0) for q in qs])
base=simg(lambda p:p>0,g=0); full=simg(lambda p:p>0)
def show(n,m):
    dacc=m[:,0]-base[:,0]; dg=m[:,1]-base[:,1]; idx=rng.integers(0,50,(2000,50)); c=np.percentile(dacc[idx].mean(1),[2.5,97.5]); e=np.percentile(dg[idx].mean(1),[2.5,97.5])
    print(f'{n:14s} acc {m[:,0].mean():.1f} groups {m[:,1].mean():.2f} | vs host acc {dacc.mean():+.1f} [{c[0]:+.1f},{c[1]:+.1f}] groups {dg.mean():+.2f} [{e[0]:+.2f},{e[1]:+.2f}] | groups per lost point {dg.mean()/max(-dacc.mean(),1e-9):.2f}')
show('host',base); show('HNR',full)
for r in (.03,.1,.2,.3,.5): show(f'relative {r}',simg(lambda p,r=r:p>=r*p.max()))
for r in (.01,.02,.05,.1,.15,.2,.3): show(f'absolute {r}',simg(lambda p,r=r:(p>=r)|(p==p.max())))
print('\noracle question gates (upper bounds, use labels)')
d=full-base
for tol in (0,-2.5,-5,-10): 
    use=d[:,0]>=tol; m=np.where(use[:,None],full,base); show(f'HNR if dAcc>={tol}',m); print('   questions using HNR',use.sum())

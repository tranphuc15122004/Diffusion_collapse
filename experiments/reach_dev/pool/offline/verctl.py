"""Replay: reweight each draw's own head law by the model's Yes/No judgement. Draws stay independent. Exploratory, 50 dev/val questions.
Fixed, untuned variants: soft = p * P(yes); veto = drop heads judged No (keep the law if all are No); flat = uniform over nucleus heads judged Yes."""
exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
rng=np.random.default_rng(4); V={(r['q'],r['h']):r for r in json.load(open('verify.json'))}; Y={k:v[0]/v[1] for k,v in table.items() if v[1]>0}
perm={}
for q in qs:
    ks=[k for k in V if k[0]==q]; o=rng.permutation(len(ks)); perm.update({k:V[ks[j]] for k,j in zip(ks,o)})
def re(q,l,kind,sig,src):
    s={t:src[q,t][sig] if (q,t) in src else None for t in l}
    if kind=='host': return l
    if kind=='soft': w={t:p*(1/(1+np.exp(-s[t])) if s[t] is not None else .5) for t,p in l.items()}
    if kind=='veto': w={t:p for t,p in l.items() if s[t] is None or s[t]>0}
    if kind=='flat': w={t:1. for t in l if s[t] is not None and s[t]>0}
    if kind=='flat all': w={t:1. for t in l}
    if kind=='sqrt soft': w={t:p**.5*(1/(1+np.exp(-s[t])) if s[t] is not None else .5) for t,p in l.items()}
    z=sum(w.values()); return {t:x/z for t,x in w.items()} if z>0 else l
laws={}; miss=[]
for arm in ('det','lfstart2','tlc10','egi'):
    for q in qs:
        for s in seeds:
            z=np.load(logs[(s,q,arm)][1]); 
            for d in range(8):
                k=int(np.nonzero(z['masked'][:,d])[0].max()); p=z['sample'][k,d].astype(float); i=p>0; l=dict(zip(z['ids'][k,d][i].tolist(),(p[i]/p[i].sum()).tolist())); laws[arm,q,s,d]=l; miss.append(sum(p for t,p in l.items() if (q,t) not in V))
print('nucleus mass without a verdict %.3f'%np.mean(miss))
def ev(arm,kind,sig='yesno_open',src=V):
    o=[]
    for q in qs:
        r=[]
        for s in seeds:
            m={}; a=0
            for d in range(8):
                l=re(q,laws[arm,q,s,d],kind,sig,src); a+=sum(p*Y.get((q,t),0) for t,p in l.items())/8
                for t,p in l.items(): m[t]=m.get(t,1.)*(1-p)
            r.append((a*100,sum(Y.get((q,t),0)*(1-x) for t,x in m.items())))
        o.append(np.mean(r,0))
    return np.array(o)
ci=lambda v:(lambda b:f'{v.mean():+.2f} [{b[0]:+.2f},{b[1]:+.2f}]')(np.percentile(v[rng.integers(0,len(v),(4000,len(v)))].mean(1),[2.5,97.5]))
def re(q,l,kind,sig,src):
    a,b=kind
    w={}
    for t,p in l.items():
        s=src[q,t][sig] if (q,t) in src else 0.
        w[t]=p**a*(1/(1+np.exp(-s)))**b
    z=sum(w.values()); return {t:x/z for t,x in w.items()}
def at(curve,g):  # accuracy of a reference curve at the same number of groups, per question set mean
    c=sorted(curve,key=lambda x:x[1]); xs=[x[1] for x in c]; ys=[x[0] for x in c]; return np.interp(g,xs,ys)
for arm in ('lfstart2','tlc10'):
    temp={a:ev(arm,(a,0)) for a in (1,.8,.65,.5,.35,.2,0)}; print(arm,'flattening only:',' '.join(f'p^{a}: {r[:,0].mean():.1f}/{r[:,1].mean():.2f}' for a,r in temp.items()))
    for sig,n in (('yesno_open','first token'),('yesno','full answer')):
        for a,b in ((1,1),(.5,1),(.5,2),(0,1),(0,2)):
            r=ev(arm,(a,b),sig); sh=[]
            for j in range(6):
                pm={}
                for q in qs:
                    ks=[k for k in V if k[0]==q]; o=rng.permutation(len(ks)); pm.update({k:V[ks[i]] for k,i in zip(ks,o)})
                sh.append(ev(arm,(a,b),sig,pm).mean(0))
            sh=np.mean(sh,0); c=ev(arm,(a,0)); d=r-c
            # accuracy gain over pure flattening at the same groups, bootstrap by question over the whole curve
            G=[]
            for _ in range(1000):
                i=rng.integers(0,50,50); G.append(r[i,0].mean()-at([(t[i,0].mean(),t[i,1].mean()) for t in temp.values()],r[i,1].mean()))
            print(f'   {n:11s} p^{a} yes^{b}: {r[:,0].mean():.1f}/{r[:,1].mean():.2f} | same flattening, no verdict {c[:,0].mean():.1f}/{c[:,1].mean():.2f} | shuffled verdict {sh[0]:.1f}/{sh[1]:.2f} | accuracy over flattening curve at equal groups {np.mean(G):+.2f} [{np.percentile(G,2.5):+.2f},{np.percentile(G,97.5):+.2f}]')

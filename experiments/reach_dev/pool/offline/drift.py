"""Martingale check: if the model's conditionals were consistent, the draw-averaged head law at commit would equal the head law on the empty canvas for ANY order rule
that does not look at sampled values. Measure the average shift (total variation of the draw-mean law), split-half noise as reference."""
exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
rng=np.random.default_rng(1)
def ml(v):
    o=collections.Counter()
    for ids,p in v:
        for i,x in zip(ids,p): o[i]+=x/len(v)
    return o
tv=lambda a,b:.5*sum(abs(a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))
for arm in ('lfstart2','tlc10','prefix17','det'):
    T=[];N=[];A=[];
    for q in qs:
        c=[];z0=None
        for s in seeds:
            z=np.load(logs[(s,q,arm)][1])
            for d in range(8):
                k=int(np.nonzero(z['masked'][:,d])[0].max()); r=z['raw'][k,d].astype(float); c.append((z['ids'][k,d].tolist(),r/r.sum()))
            z0=dict(zip(z['ids'][0,0].tolist(),(z['raw'][0,0].astype(float)/z['raw'][0,0].astype(float).sum()).tolist()))
        m=ml(c); T.append(tv(m,z0)); p=rng.permutation(16); N.append(tv(ml([c[i] for i in p[:8]]),ml([c[i] for i in p[8:]])))
    T=np.array(T); ix=rng.integers(0,50,(3000,50)); lo,hi=np.percentile(T[ix].mean(1),[2.5,97.5]); print(f'{arm:9s} shift of the draw-mean raw head law from the empty canvas: TV {T.mean():.3f} [{lo:.3f},{hi:.3f}], split-half noise {np.mean(N):.3f}')

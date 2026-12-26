exec(open('ceiling2.py').read().split("rows=pickle")[0])
rng=np.random.default_rng(3); full={k:v[0]/v[1] for k,v in table.items() if v[1]>0}
def load(arm):
    out=[]
    # arm-specific P(correct|head) with the pooled value as back-off (weight 2)
    own=collections.defaultdict(lambda:[0,0])
    for d in dirs[:2]:
        for f in glob.glob(f'{d}/*.json'):
            r=json.load(open(f))
            if r.get('id') in qs and r.get('arm') in ((arm,'lf_iid') if arm=='lfstart2' else (arm,)):
                for ids,g in zip(r['ids'],r['groups']): t=own[(r['id'],ids[0])]; t[0]+=g is not None; t[1]+=1
    lab=lambda k:(own[k][0]+2*full.get(k,0))/(own[k][1]+2)
    for s in seeds:
        for q in qs:
            r,p=logs[(s,q,arm)]; z=np.load(p); C=[int(np.nonzero(z['masked'][:,d])[0].max()) for d in range(8)]; L=[]
            for d in np.argsort(C,kind='stable'):
                w=z['sample'][C[d],d].astype(float); k=w>0; ids=z['ids'][C[d],d][k].tolist(); L.append((C[d],ids,w[k]/w[k].sum(),[lab((q,t)) for t in ids]))
            out.append((q,L,np.mean([g is not None for g in r['groups']])*100,len({g for g in r['groups'] if g is not None})))
    return out
def sim(cells,mode,R=30):
    a=collections.defaultdict(list)
    for q,L,_,_ in cells:
        for _ in range(R):
            done=[]; hits=0; got=set()
            for c,ids,p,y in L:
                vis={'iid':[], 'earlier':[t for cc,t in done if cc<c], 'chain':[t for _,t in done]}[mode]
                n=np.array([vis.count(t) for t in ids]); w=p*np.exp(-G*n/T); i=rng.choice(len(ids),p=w/w.sum()); done.append((c,ids[i])); ok=rng.random()<y[i]; hits+=ok
                if ok: got.add(ids[i])
            a[q].append((hits/8*100,len(got)))
    return np.array([np.mean(a[q],axis=0) for q in qs])
for arm in ('det','prefix17','tlc10','egi','lfstart2'):
    c=load(arm); ob=np.mean([(x[2],x[3]) for x in c],axis=0); b=sim(c,'iid'); print(f'{arm:9s} observed {ob[0]:.1f}/{ob[1]:.2f}  replay iid {b[:,0].mean():.1f}/{b[:,1].mean():.2f}',end='')
    for m in ('earlier','chain'):
        v=sim(c,m); d=v-b; ix=rng.integers(0,50,(2000,50)); lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5],axis=0)
        print(f' | {m} {v[:,0].mean():.1f}/{v[:,1].mean():.2f} (dAcc {d[:,0].mean():+.1f} [{lo[0]:+.1f},{hi[0]:+.1f}], dGrp {d[:,1].mean():+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}])',end='')
    print(flush=True)

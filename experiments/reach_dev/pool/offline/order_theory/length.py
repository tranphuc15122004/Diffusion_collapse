import math
src=open('gap.py').read().split('# 1. order')[0]; exec(src)
exec('def lawgap'+open('gap.py').read().split('def lawgap')[1].split("ref={a")[0])
H=lambda c:(lambda p:-(p*np.log(p)).sum())(np.array(list(c.values()),float)/sum(c.values()))
C=collections.Counter
print('share of uniform-order entropy inside the stop tail: 62 stops', round(math.lgamma(63)/math.lgamma(65),3),' 61 stops',round(math.lgamma(62)/math.lgamma(65),3))
print('PL15 weight of a position with p=.99 relative to one with p=.4:',round(math.exp((.99-.4)/.15),1))
for a in arms:
    hh=[];hl=[];hj=[];multi=[]
    for q in qs:
        x=[(ntok(R[(s,q,a)]['ids'][d]),R[(s,q,a)]['ids'][d][0]) for s in seeds for d in range(8)]
        hl.append(H(C(k for k,_ in x)));hh.append(H(C(t for _,t in x)));hj.append(H(C(x)));multi.append(len({k for k,_ in x})>1)
    mi=np.array(hl)+np.array(hh)-np.array(hj); null=[]
    for _ in range(20):
        t=[]
        for q in qs:
            x=[(ntok(R[(s,q,a)]['ids'][d]),R[(s,q,a)]['ids'][d][0]) for s in seeds for d in range(8)]; p=rng.permutation(16); y=[(x[i][0],x[p[i]][1]) for i in range(16)]
            t.append(H(C(k for k,_ in y))+H(C(h for _,h in y))-H(C(y)))
        null.append(np.mean(t))
    print(f'{a:9s} H(length) {np.mean(hl):.2f} H(head) {np.mean(hh):.2f} I(length;head) {mi.mean():.2f} (permuted null {np.mean(null):.2f}); questions with >1 length {np.mean(multi):.2f}')
g=collections.defaultdict(lambda:C())
for (s,q,a),r in R.items():
    for d in range(8):
        if r['groups'][d] is not None: g[(q,r['groups'][d])][min(ntok(r['ids'][d]),3)]+=1
print('distinct correct groups by usual length 1/2/3+:',C(v.most_common(1)[0][0] for v in g.values()))
for a in arms:
    f=collections.defaultdict(set)
    for s in seeds:
        for q in qs:
            for d in range(8):
                if R[(s,q,a)]['groups'][d] is not None: f[(s,q)].add(R[(s,q,a)]['groups'][d])
    c=C(g[(q,x)].most_common(1)[0][0] for (s,q),v in f.items() for x in v); print(a,'groups found per question-seed by usual length',{k:round(c[k]/(len(qs)*len(seeds)),2) for k in (1,2,3)})
allseeds=list(seeds)
for s0 in allseeds:
    seeds=[s0]
    ref={}
    for a in ('det','lfstart2'):
        L=[]
        for q in qs:
            D=collections.defaultdict(float); z=Z[(s0,q,a)]
            for d in range(8): add(D,z['ids'][com(z,d),d],z['sample'][com(z,d),d],1.)
            n=sum(D.values()); L.append(score(q,{k:v/n for k,v in D.items()}))
        ref[a]=np.mean(L,axis=0)
    print('seed',s0,'det',ref['det'].round(3),'lfstart2',ref['lfstart2'].round(3),'guard m=5',lawgap('det',5)[0].mean(0).round(3),'m=8',lawgap('det',8)[0].mean(0).round(3))

src=open('gap.py').read(); exec(src.split('# 1. order')[0]); exec('def lawgap'+src.split('def lawgap')[1].split("ref={a")[0]); ci=lambda x:np.percentile(x[bi].mean(1),[2.5,97.5]).round(2); Cn=collections.Counter
g=collections.defaultdict(Cn)
for (s,q,a),r in R.items():
    for d in range(8):
        if r['groups'][d] is not None: g[(q,r['groups'][d])][min(ntok(r['ids'][d]),3)]+=1
use={k:v.most_common(1)[0][0] for k,v in g.items()}
# usual length judged without the two arms compared (tlc10, egi, prefix17 only) as a circularity check
g2=collections.defaultdict(Cn)
for (s,q,a),r in R.items():
    if a in ('tlc10','egi','prefix17'):
        for d in range(8):
            if r['groups'][d] is not None: g2[(q,r['groups'][d])][min(ntok(r['ids'][d]),3)]+=1
use2={k:v.most_common(1)[0][0] for k,v in g2.items()}
def tab(a,U):
    M=np.zeros((len(qs),3))
    for i,q in enumerate(qs):
        for s in seeds:
            for x in {x for x in R[(s,q,a)]['groups'] if x is not None}: M[i,U.get((q,x),0)-1 if (q,x) in U else 0]+=1/len(seeds)
    return M
T={a:tab(a,use) for a in arms}; T2={a:tab(a,use2) for a in arms}
for a in arms:
    if a=='det': continue
    for nm,X in (('all',T),('indep',T2)):
        D=X[a]-X['det']; print(f'{a:9s} minus det [{nm}] groups with usual length 1: {D[:,0].mean():+.2f} {ci(D[:,0])}  2: {D[:,1].mean():+.2f} {ci(D[:,1])}  3+: {D[:,2].mean():+.2f} {ci(D[:,2])}')
for a in arms:
    L=[(ntok(R[(s,q,a)]['ids'][d]),R[(s,q,a)]['groups'][d] is not None) for s in seeds for q in qs for d in range(8)]
    print(a,'draws/accuracy by length',{k:(round(np.mean([min(l,3)==k for l,_ in L]),2),round(100*np.mean([c for l,c in L if min(l,3)==k]),1)) for k in (1,2,3)})
S=list(seeds)
for s0 in S:
    seeds=[s0]; ref={}
    for a in ('det','lfstart2'):
        L=[]
        for q in qs:
            D=collections.defaultdict(float); z=Z[(s0,q,a)]
            for d in range(8): add(D,z['ids'][com(z,d),d],z['sample'][com(z,d),d],1.)
            n=sum(D.values()); L.append(score(q,{k:v/n for k,v in D.items()}))
        ref[a]=np.mean(L,axis=0)
    print('seed',s0,'det',ref['det'].round(2),'lfstart2',ref['lfstart2'].round(2),'guard m=5',lawgap('det',5)[0].mean(0).round(2),'m=8',lawgap('det',8)[0].mean(0).round(2))

src=open('gap.py').read(); exec(src.split('# 1. order')[0]); exec('def lawgap'+src.split('def lawgap')[1].split("ref={a")[0]); ci=lambda x:np.percentile(x[bi].mean(1),[2.5,97.5]).round(2)
# same-accuracy comparison: groups at equal expected hits. Mix lfstart2 law toward det law until accuracy equals the guard arm, question-mean level.
L=lambda a:[law[(q,a)] for q in qs]
def ev(D): return np.array([score(q,d) for q,d in zip(qs,D)])
def mix(A,B,w): return [{t:(1-w)*x.get(t,0)+w*y_.get(t,0) for t in {*x,*y_}} for x,y_ in zip(A,B)]
G,_,_=lawgap('det',5); F,D=L('lfstart2'),L('det')
f,d=ev(F),ev(D); w=np.clip((G[:,0].mean()-f[:,0].mean())/(d[:,0].mean()-f[:,0].mean()),0,1); M=ev(mix(F,D,w)); x=(G-M)[:,1]
print('mix weight',round(w,2),'mix',M.mean(0).round(3),'guard',G.mean(0).round(3),'groups difference at equal accuracy',x.mean().round(3),ci(x))
# groups by usual length for the guard law
g=collections.defaultdict(collections.Counter)
for (s,q,a),r in R.items():
    for k in range(8): g[(q,r['ids'][k][0])][min(ntok(r['ids'][k]),3)]+=1
for nm,X in (('det',D),('lfstart2',F),('guard5',None)):
    if X is None:
        X=[]
        for q in qs:
            H=collections.defaultdict(float); z=Z[(seeds[0],q,'det')]; r=R[(seeds[0],q,'det')]
            for k in range(8):
                o=np.array(r['order'][k]); e=np.array([t in EOS for t in r['ids'][k]]); c=com(z,k); near=o[1:6][e[1:6]]; t=min(int(near.min()) if len(near) else c,c); add(H,z['ids'][t,k],z['sample'][t,k],1/8)
            n=sum(H.values()); X.append({t:v/n for t,v in H.items()})
    T=np.zeros((len(qs),3))
    for i,(q,Dq) in enumerate(zip(qs,X)):
        for t,v in Dq.items():
            if g[(q,t)]: T[i,g[(q,t)].most_common(1)[0][0]-1]+=1-(1-v*y(q,t))**8
    print(nm,'expected groups@8 by usual length of the head 1/2/3+',T.mean(0).round(2))
for N in (8,16,32,75): print('guard5 law, N draws',N,round(np.mean([sum(1-(1-v*y(q,t))**N for t,v in Dq.items()) for q,Dq in zip(qs,X)]),2))

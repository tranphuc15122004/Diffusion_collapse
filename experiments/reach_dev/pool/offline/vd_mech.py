"""What did the verdict do? Per question: probability of the modal first token, its verdict, and accuracy/groups change of m3b_v against m3b_s and m3."""
import json,sys,collections,numpy as np
R=[json.loads(l) for l in open(sys.argv[1])]; D={(r['arm'],r['seed'],r['id']):r for r in R}; Q=sorted({r['id'] for r in R}); S=sorted({r['seed'] for r in R})
acc=lambda r:np.mean([g is not None for g in r['groups']])*100; ng=lambda r:len({g for g in r['groups'] if g is not None})
# questions split by accuracy of plain m3: always wrong, mixed, always right
b=collections.defaultdict(list)
for q in Q:
    a=np.mean([acc(D['m3',s,q]) for s in S]); b['0-20' if a<=20 else '20-80' if a<80 else '80-100'].append(q)
for k in ('0-20','20-80','80-100'):
    v=b[k]; print('m3 accuracy',k,len(v),'questions |',' | '.join(f"{a} {np.mean([acc(D[a,s,q]) for s in S for q in v]):.1f}/{np.mean([ng(D[a,s,q]) for s in S for q in v]):.2f}" for a in ('m3','m3_v','m3b_s','m3b_v','lf_hnr','tlc10')))
# live verdict: accuracy of draws by the verdict of their own first token
p,y=[],[]
for s in S:
    for q in Q:
        r=D['m3b_v',s,q]; v={int(t):x for t,x in r['verdicts'].items()}
        for h,g in zip(r['head'],r['groups']):
            if h in v: p.append(v[h]); y.append(g is not None)
p,y=np.array(p),np.array(y)
print('draws of m3b_v by verdict of their first token:',' '.join(f'{lo:.1f}-{hi:.1f}: n={((p>=lo)&(p<hi)).sum()} acc={y[(p>=lo)&(p<hi)].mean()*100 if ((p>=lo)&(p<hi)).any() else float("nan"):.0f}' for lo,hi in ((0,.3),(.3,.5),(.5,.7),(.7,.85),(.85,1.01))))

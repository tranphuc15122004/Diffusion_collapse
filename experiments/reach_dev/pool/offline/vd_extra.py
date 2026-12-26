"""Extra read-out for PREREG_VERDICT.md: criteria, share of draws on the most common first token, live judgement quality, extra cost."""
import json,sys,collections,numpy as np
R=[json.loads(l) for l in open(sys.argv[1])]; D={(r['arm'],r['seed'],r['id']):r for r in R}; Q=sorted({r['id'] for r in R}); S=sorted({r['seed'] for r in R}); rng=np.random.default_rng(1)
f=lambda r:(np.mean([g is not None for g in r['groups']])*100,len({g for g in r['groups'] if g is not None}))
M={a:np.array([[f(D[a,s,q]) for s in S] for q in Q],float).mean(1) for a in {r['arm'] for r in R}}
def c(a,b):
    d=M[a]-M[b]; ci=np.percentile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[2.5,97.5],axis=0); return d.mean(0),ci
for n,a,b in (('V1','m3b_v','m3'),('V2','m3b_v','m3b_s'),('V3','m3b_v','tlc10'),('m3_v - m3','m3_v','m3'),('m3b_v - lf_hnr','m3b_v','lf_hnr'),('m3_v - tlc10','m3_v','tlc10')):
    m,ci=c(a,b); print(f'{n:15s} {a}-{b}: accuracy {m[0]:+.2f} [{ci[0][0]:+.2f},{ci[1][0]:+.2f}] groups {m[1]:+.3f} [{ci[0][1]:+.3f},{ci[1][1]:+.3f}]')
for a in sorted(M):
    print(a,'top-token share %.2f'%np.mean([collections.Counter(D[a,s,q]['head']).most_common(1)[0][1]/8 for s in S for q in Q]),'questions with accuracy 0: %.2f'%np.mean([f(D[a,s,q])[0]==0 for s in S for q in Q]))
v=[r['verdict_rows'] for r in R if r.get('verdict_rows') is not None]; print('extra short rows per question: median %d, mean %.1f, max %d'%(np.median(v),np.mean(v),max(v)))
a='m3b_v'; d=(M[a]-M['m3']); o=np.argsort(d[:,0]); print('largest accuracy losses/gains vs m3',[(Q[i],round(d[i,0]),d[i,1]) for i in o[:5]],[(Q[i],round(d[i,0]),d[i,1]) for i in o[-5:]])

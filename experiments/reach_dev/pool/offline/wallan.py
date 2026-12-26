"""Test predictions W1-W5 of PREREG_WALL.md."""
import numpy as np, sys
exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
import pickle
z=np.load(sys.argv[1]); names=[str(n) for n in z['names']]; rng=np.random.default_rng(5)
_,L,_=pickle.load(open('walllaw.pkl','rb')); Y={k:v[0]/v[1] for k,v in table.items() if v[1]>0}
def law(i,p):
    p=p.astype(float); q=(p/p.sum())**(1/.6); q/=q.sum(); o=np.argsort(-q); c=np.cumsum(q[o]); k=o[:int(np.searchsorted(c,.95))+1]; r=q[k]/q[k].sum(); return dict(zip(i[k].tolist(),r.tolist()))
H=lambda l:-sum(p*np.log(p) for p in l.values())
def ci(v): v=np.array(v); b=np.percentile(v[rng.integers(0,len(v),(4000,len(v)))].mean(1),[2.5,97.5]); return f'{v.mean():+.2f} [{b[0]:+.2f},{b[1]:+.2f}]'
for mode in ('unified_fewshot','chat_template'):
    Q=sorted({k.split('|')[1] for k in z.files if k.startswith(mode)}); A={q:{n:law(z[f'{mode}|{q}|ids'][i],z[f'{mode}|{q}|p'][i]) for i,n in enumerate(names)} for q in Q}
    h={n:np.array([H(A[q][n]) for q in Q]) for n in names}; tv=lambda a,b:.5*sum(abs(a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))
    print('\n==',mode,len(Q),'questions; entropy with no wall %.2f'%h['none'].mean())
    for kind in ('wall','one','nl'): print('  ',kind,' '.join(f"{n[len(kind):]}:{h[n].mean():.2f}(tv{np.mean([tv(A[q][n],A[q]['none']) for q in Q]):.2f})" for n in names if n.startswith(kind)))
    print('  W1 wall2-none',ci(h['wall2']-h['none']),'| W2 relative change wall8',f"{h['wall8'].mean()/h['none'].mean()-1:+.1%}",'wall16',f"{h['wall16'].mean()/h['none'].mean()-1:+.1%}")
    print('  W3 one2/wall2 effect %.2f'%((h['one2']-h['none']).mean()/(h['wall2']-h['none']).mean()),'| W5 nl2-none',ci(h['nl2']-h['none']),'wall2-nl2',ci(h['wall2']-h['nl2']))
    # top-1 changes and mass by labels (few-shot ids only match the labels of the few-shot runs)
    print('  mode of the head changes at wall2: %.2f, wall3: %.2f, wall8: %.2f'%tuple(np.mean([max(A[q][n],key=A[q][n].get)!=max(A[q]['none'],key=A[q]['none'].get) for q in Q]) for n in ('wall2','wall3','wall8')))
    if mode=='unified_fewshot':
        for w in ('wall2','wall3','wall4','wall8'):
            G=collections.defaultdict(list); f=[]
            for q in Q:
                f.append(sum(p for t,p in A[q][w].items() if (q,t) in Y))
                for t,p in A[q]['none'].items():
                    if (q,t) in Y and (q,t) in L: G[L[q,t]>=2,Y[q,t]>=.5].append((p,A[q][w].get(t,0)))
            print('  W4',w,'labelled mass %.2f'%np.mean(f),{('long' if a else 'short')+('+correct' if b else '+wrong'):f'{sum(x[1] for x in v)/sum(x[0] for x in v):.2f} (n{len(v)}, mass {sum(x[0] for x in v):.1f})' for (a,b),v in sorted(G.items())})
        for w in names:
            a=[sum(p*Y.get((q,t),0) for t,p in A[q][w].items())/max(sum(p for t,p in A[q][w].items() if (q,t) in Y),1e-9)*100 for q in Q]; g=[sum(Y.get((q,t),0)*(1-(1-p)**8) for t,p in A[q][w].items()) for q in Q]
            print(f'     {w:7s} acc on labelled mass {np.mean(a):.1f} groups@8 {np.mean(g):.2f}',end=' |' if names.index(w)%3!=2 else '\n')
        print()
    T=[]
    for q in Q:
        pv=z[f'{mode}|{q}|tower_pv'].astype(float); pv/=pv.sum(); m={}
        for i in range(16):
            for t,p in law(z[f'{mode}|{q}|tower_ids'][i],z[f'{mode}|{q}|tower_p'][i]).items(): m[t]=m.get(t,0)+pv[i]*p
        T.append((tv(m,A[q]['none']),H(m)-H(A[q]['none'])))
    print('  tower test: TV of averaged law vs direct',ci([t[0] for t in T]),'entropy change',ci([t[1] for t in T]))

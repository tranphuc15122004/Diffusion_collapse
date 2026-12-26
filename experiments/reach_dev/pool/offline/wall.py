"""Does the head law depend on time, or only on how close the wall of committed stop tokens is? All five logged schedules.
order[p] = 1-based step at which position p was committed; at 0-based step t the visible commits are those with order[p] <= t."""
exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
import pickle
STOP={126081,126348}; out=[]
for arm in ('det','prefix17','tlc10','lfstart2','egi'):
    for q in qs:
        for s in seeds:
            r,f=logs[(s,q,arm)]; z=np.load(f); S,I,M=z['sample'],z['ids'],z['masked']
            for d in range(8):
                st=np.array(r['order'][d]); stop=np.array([i in STOP for i in r['ids'][d]]); c=int(np.nonzero(M[:,d])[0].max()); assert st[0]-1==c,(st[0],c)
                for t in range(c+1):
                    p=S[t,d].astype(float); p=p[p>0]; vis=(st<=t); vis[0]=False
                    w=np.nonzero(vis&stop)[0]; con=np.nonzero(vis&~stop)[0]; wall=int(w.min()) if len(w) else 64
                    out.append((arm,q,s,d,t,c,wall,len(con)>0,int(vis.sum()),-(p*np.log(p)).sum(),p.max(),float(sum(p0 for i0,p0 in zip(I[t,d].tolist(),S[t,d].tolist()) if i0 in STOP))))
pickle.dump(out,open('wall.pkl','wb')); print(len(out))
A=[o for o in out if not o[7]]  # no content committed yet
bins=[(1,1),(2,2),(3,3),(4,5),(6,8),(9,16),(17,32),(33,63),(64,64)]
print('head entropy by distance of the nearest committed stop token (no content committed yet), question-averaged; n = draw-steps')
for arm in ('det','prefix17','tlc10','lfstart2','egi','ALL'):
    line=[]
    for lo,hi in bins:
        v=collections.defaultdict(list)
        for o in A:
            if (arm=='ALL' or o[0]==arm) and lo<=o[6]<=hi: v[o[1]].append(o[9])
        line.append(f'{lo}-{hi}: {np.mean([np.mean(x) for x in v.values()]):.2f} (q{len(v)},n{sum(map(len,v.values()))})' if len(v)>=15 else f'{lo}-{hi}: --')
    print(f'{arm:9s}',' | '.join(line))

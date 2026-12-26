"""Time versus wall distance: within-question regression of head entropy, and matched comparison at the same distance but early/late steps."""
import pickle,collections,numpy as np
o=[x for x in pickle.load(open('wall.pkl','rb')) if not x[7] and x[0] in('det','prefix17','tlc10','lfstart2')]
q=np.array([x[1] for x in o]); t=np.array([x[4] for x in o],float); w=np.array([min(x[6],64) for x in o]); H=np.array([x[9] for x in o]); n=np.array([x[8] for x in o],float)
U=sorted(set(q)); B=[(1,2),(3,3),(4,5),(6,64)]; D=np.stack([(w>=a)&(w<=b) for a,b in B[:-1]],1).astype(float)
def dem(v): 
    v=v.astype(float).copy()
    for u in U: m=q==u; v[m]-=v[m].mean(0)
    return v
def fit(X):
    X=dem(X); y=dem(H); b=np.linalg.lstsq(X,y,rcond=None)[0]; return b,1-((y-X@b)**2).sum()/(y**2).sum()
print('within-question R2: step only %.3f | wall distance only %.3f | both %.3f'%(fit(t[:,None])[1],fit(D)[1],fit(np.c_[D,t])[1]), 'step slope with wall held: %.4f per step'%fit(np.c_[D,t])[0][-1])
for a,b in B:
    m=(w>=a)&(w<=b); r=[]
    for u in U:
        e=H[m&(q==u)&(t<=12)]; l=H[m&(q==u)&(t>=20)]
        if len(e)>=5 and len(l)>=5: r.append((e.mean(),l.mean()))
    r=np.array(r); print(f'distance {a}-{b}: early steps (<=12) {r[:,0].mean():.2f}, late steps (>=20) {r[:,1].mean():.2f}, questions {len(r)}')

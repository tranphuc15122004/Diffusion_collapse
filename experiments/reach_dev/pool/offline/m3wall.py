"""At what wall distance does each arm commit the head? Six seeds, 30 DEV questions. order[p] = 1-based commit step."""
import json,glob,collections,numpy as np
STOP={126081,126348}; D={}
for f in glob.glob('experiments/reach_dev/colab_runs/**/cells/*.json',recursive=True):
    r=json.load(open(f))
    if r.get('arm') in ('m3','pl15','risk','rcd05','v2','det','tlc10','egi','LFstart2','LFstart1','leftFloor','GuardFloor') and 'order' in r: D.setdefault((r['arm'],r['seed'],r['id']),r)
out=collections.defaultdict(list); acc=collections.defaultdict(lambda:collections.defaultdict(list))
for (a,s,i),r in D.items():
    for ids,o,g in zip(r['ids'],r['order'],r['groups']):
        st=np.array(o); 
        if st.min()<0 or len(st)!=64: continue
        stop=np.array([t in STOP for t in ids]); vis=st<st[0]; vis[0]=False; w=np.nonzero(vis&stop)[0]; tie=np.nonzero((st==st[0])&stop)[0]; tie=tie[tie>0]
        b=int(w.min()) if len(w) else 64; k='1' if b==1 else '2' if b==2 else '3' if b==3 else '4-5' if b<=5 else '>=6'
        if (vis&~stop).any(): k='content first'
        out[a].append((k,g is not None)); 
ks=['1','2','3','4-5','>=6','content first']
print('share of draws by wall distance when the head is committed | accuracy in that bin'); 
for a,v in out.items():
    c=collections.Counter(k for k,_ in v); print(f'{a:11s} n={len(v)}',' '.join(f'{k}: {c[k]/len(v):.2f}/{np.mean([h for kk,h in v if kk==k])*100 if c[k] else float("nan"):.0f}%' for k in ks))

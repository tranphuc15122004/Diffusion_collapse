"""When on the Det path does the head law collapse, and what was committed just before? Uses 'order' (positions per step) and logged head laws."""
exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
r=logs[(seeds[0],qs[0],'det')][0]; print('order sample',str(r['order'][0])[:160], 'len',len(r['order'][0]))
import collections
STOP={126081,126348}
def top(z,t,d): p=z['sample'][t,d].astype(float); return p.max(), -(p[p>0]*np.log(p[p>0])).sum(), int((p>0).sum())
rows=[]
for q in qs:
    for s in seeds:
        r,f=logs[(s,q,'det')]; z=np.load(f)
        for d in range(8):
            o=r['order'][d]; st=np.full(64,-1)
            flat=o if isinstance(o[0],int) else None
            if flat is not None and len(o)==64: st=np.array(o)
            else:
                for t,ps in enumerate(o):
                    for p in (ps if isinstance(ps,list) else [ps]): st[p]=t
            c=int(np.nonzero(z['masked'][:,d])[0].max()); H=[top(z,t,d)[1] for t in range(c+1)]
            near=sorted((int(st[p]),p,r['ids'][d][p] in STOP) for p in range(1,5))
            rows.append((q,c,H,st[:6].tolist(),[r['ids'][d][p] in STOP for p in range(6)],st[0]==c))
print('commit step matches order field: %.2f'%np.mean([x[5] for x in rows]), rows[0][3], rows[0][1])
A=np.array([np.interp(np.arange(-12,1)+x[1],np.arange(x[1]+1),x[2]) for x in rows]); print('mean head entropy at steps before commit (-12..0):',A.mean(0).round(2))
drops=collections.Counter(); base=collections.Counter(); ev=collections.defaultdict(list)
for q,c,H,st,stop,_ in rows:
    for t in range(1,c+1):
        new=[p for p in range(1,6) if st[p]==t-1]; k='none of 1-5' if not new else ('stop' if all(stop[p] for p in new) else 'content')+' at '+('1' if 1 in new else '2-5')
        ev[k].append(H[t]-H[t-1])
for k,v in sorted(ev.items(),key=lambda x:np.mean(x[1])): print(f'  after committing {k:20s} n={len(v):6d} mean change of head entropy {np.mean(v):+.3f}')

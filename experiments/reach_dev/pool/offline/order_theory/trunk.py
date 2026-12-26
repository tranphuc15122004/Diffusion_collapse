exec(open('gap.py').read().split('# 1. order')[0])
for a in arms:
    F=[];G=[]
    for q in qs:
        for s in seeds:
            r=R[(s,q,a)]; O=np.array(r['order']); I=np.array([x[:64] for x in r['ids']])
            def canv(t): return np.where(O<=t,I,-1)
            F.append(next((t for t in range(33) if len({tuple(x) for x in canv(t)})>1),33))
            G.append(min(com(Z[(s,q,a)],d) for d in range(8)))
    F=np.array(F); print(f'{a:9s} passes with identical canvases across 8 draws: median {np.median(F):.0f} mean {F.mean():.1f} p10 {np.percentile(F,10):.0f} p90 {np.percentile(F,90):.0f}; earliest head step mean {np.mean(G)+1:.1f}')

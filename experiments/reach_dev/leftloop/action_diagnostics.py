"""Run on Colab. Descriptive support and heterogeneity, never use as labels in policy."""
import numpy as np,json,csv,pathlib
base=pathlib.Path('/content/pac18')
p=base/'lf19'
records=[]
for j in range(30):
    d=json.loads((base/f'round2/cells/404_{j:02}_det.json').read_text())
    for a in ['H70','H90','Hflat','Hwait','Hcurrent']:
        row=json.loads((p/f'targets6/cells/404_{j:02}_{a}.json').read_text())
        for draw,ys in enumerate(zip(d['groups'],row['groups'])):
            ev=[(t,v[draw]) for t,v in enumerate(row['action_trace']) if v[draw][1]]
            if not ev:
                assert ys[0]==ys[1]
                continue
            t,(_,_,h,delta,dep,_,_,_)=ev[0]
            y,y2=ys
            records.append([a,j,draw,t,h,delta,dep,int(y is None and y2 is not None),
                int(y is not None and y2 is None),int(y2 is not None and y2 not in d['groups'])])
with (base/'action_diag.csv').open('w') as f:
    w=csv.writer(f);w.writerow('arm j draw t alt gap gini rescue loss novel_vs_Det'.split());w.writerows(records)
for a in ['H90','H70','Hflat','Hcurrent']:
    x=np.array([r[1:] for r in records if r[0]==a])
    print(a,len(x),'rescue,loss,novel',x[:,-3:].sum(0))
    if a!='H90':continue
    for label,col,edges in [('step',2,[0,1,2,4,8]),('alt',3,[0,.2,.4,.6,.8,1.1]),('gap',4,[0,.25,.50,.75,1.1]),('dep',5,[0,1e-7,.05,.2,1.1])]:
        for l,r in zip(edges,edges[1:]):
            b=x[(x[:,col]>=l)&(x[:,col]<r)]
            print(label,l,r,len(b),b[:,-3:].sum(0))

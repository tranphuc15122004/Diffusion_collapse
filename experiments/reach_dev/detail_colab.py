from pathlib import Path
from collections import Counter
import json
from statistics import mean
root=Path('/content/pac18')
audit=json.loads((root/'audit18/audit.json').read_text())
questions={i['id']:i for i in map(json.loads,(root/'data/frozen/coverageqa.jsonl').read_text().splitlines())}
result={}
for name in audit['arms']:
    rows=[]
    for folder in ('cells','sweep18/cells','timed18/cells'):
        for p in (root/folder).glob('*_'+name+'.json'):
            d=json.loads(p.read_text())
            if d['id'] not in audit['pairs'][name]['risk']['per_prompt'] or str(d['seed']) not in audit['seeds']:continue
            rows.append(d)
    result[name]={}
    for r in rows:
        info=[]
        for j,(order,ids) in enumerate(zip(r['order'],r['ids'])):
            stop=next((i for i,t in enumerate(ids) if t in (126081,126348)),64)
            first=order[0]-1
            boundary=next((s for s in sorted(set(order)) if any(t in (126081,126348) and o==s for o,t in zip(order,ids))),33)-1
            info.append((first,stop,boundary))
        result[name][r['id']+'_'+str(r['seed'])]=info
    arr=[x for z in result[name].values() for x in z]
    if name in ('floorDelay','floorFront','first4','first0','first7','first11','risk','det','rcd05','stable','floorRamp','floorBand','v2','pac','survive4','soft4'):
        print(name,'t0',round(mean(x[0] for x in arr),2),'early',round(mean(x[0]<4 for x in arr),3),'mid',round(mean(4<=x[0]<8 for x in arr),3),'stop',round(mean(x[1] for x in arr),2),'empty',sum(x[1]==0 for x in arr))
for a,b in [('floorDelay','rcd05'),('first4','rcd05'),('first4','risk'),('floorDelay','risk'),('survive4','first4'),('floorFront','floorDelay')]:
    z=audit['pairs'][a][b]
    print(a,b,'recall wins/loss',z['rec']['wins'],z['rec']['losses'],'delta by size',[(k,round(v['rec'],4),round(v['eq'],3)) for k,v in z['width'].items()])
    print([(k,round(x[1],3),round(x[3],3)) for k,x in sorted(z['per_prompt'].items(),key=lambda x:-abs(x[1][1]))[:4]])
(root/'audit18/details.json').write_text(json.dumps(result))

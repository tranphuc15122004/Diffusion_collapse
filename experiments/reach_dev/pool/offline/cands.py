exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
C=collections.defaultdict(collections.Counter); ok={}
seen=set()
for d in dirs:
    for f in glob.glob(f'{d}/*.json'):
        r=json.load(open(f))
        if r.get('id') not in qs or 'ids' not in r or 'texts' not in r or r.get('prompt_mode','unified_fewshot')!='unified_fewshot': continue
        k=(r['id'],r.get('seed'),r.get('arm'),json.dumps(r['ids'][0][:4]),json.dumps(r['ids'][-1][:4]))
        if k in seen: continue
        seen.add(k)
        for ids,t,g in zip(r['ids'],r['texts'],r['groups']):
            t=t.strip()
            if t: C[r['id'],ids[0]][t]+=1; ok[r['id'],t]=g is not None
out=[]
for (q,h),c in C.items():
    if sum(c.values())>=2: t=c.most_common(1)[0][0]; out.append(dict(q=q,h=h,text=t,y=ok[q,t],n=sum(c.values())))
print(len(out),'candidates',len({o['q'] for o in out}),'questions, correct %.2f'%np.mean([o['y'] for o in out]))
by=collections.defaultdict(list); [by[o['q']].append(o['y']) for o in out]; print('questions with both kinds:',sum(0<sum(v)<len(v) for v in by.values()))
json.dump(out,open('cands.json','w'))

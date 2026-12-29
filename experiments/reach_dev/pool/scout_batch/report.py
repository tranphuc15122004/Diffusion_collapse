"""Coverage, common-hit rarefaction, pilot warnings, raw output integrity and export."""
import csv,hashlib,json,math,sys,tarfile
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from . import plan

def read(out,f):
    if (out/f).exists():
        with (out/f).open() as src:
            for line in src:
                if line.strip(): yield json.loads(line)
def valid(g): return [x for x in g if x is not None]
def pilot(out):
    small={(r['model'],r['data'],r['id'],r['arm']):len(valid(r['groups'])) for r in read(out,'cells.jsonl') if r['data'].startswith('P-')}
    msg=[]
    for m in plan.MODELS:
        for level,arms in [('P-A',('hot_j','hot_j_plus_1')),('P-Q',('det_post','openfirst'))]:
            ix=[i for i in plan.ids(level) if level=='P-Q' or int(plan.items()[i]['word'])>1]
            count=sum(all(small.get((m,level,i,a),0)>=2 for a in arms) for i in ix)
            msg.append(f"{level} {m} m>=2 {count}/{len(ix)}"+(' | Cảnh báo dữ liệu thưa. Tiếp tục mọi nhóm.' if count<4 else ''))
    print(*msg,sep='\n',flush=True)
    (out/'pilot.txt').write_text('\n'.join(msg)+'\n')
def rare(h,k):
    if k==0: return 0.
    return sum(1-math.comb(len(h)-n,k)/math.comb(len(h),k) for n in Counter(h).values())
def gap(a,b):
    x,y=valid(a),valid(b)
    k=min(len(x),len(y))
    return rare(x,k)-rare(y,k),int(k>=2)
def collision(h):
    return sum(n*(n-1) for n in Counter(h).values())/(len(h)*(len(h)-1)) if len(h)>1 else None
def save(out,name,rows):
    if not rows: return
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def checkpair(store,r,issues):
    level=r['data']
    key=r['model'],level,r['id'],r['seed']
    if level not in ('A','E','R','P-A','F'): return
    a=r['arm']
    if level=='F':
        key=(*key,a.split('_')[0])
        value=r['place'],r['kind'],r['options']['tokens']
    elif a in ('hot_j','hot_j_plus_1','hot_b','hot_b_plus_1'):
        value=[x[:r['j']-1] for x in r['ids']]
    else: return
    if key in store:
        if store.pop(key)!=value: issues.append(key)
    else: store[key]=value

def main(out):
    import numpy as np
    out=Path(out)
    needed={x for k in plan.SIZES for x in plan.cells(k)}
    seen=set()
    checks={}
    issues=[]
    diagnostics=defaultdict(list)
    stats=defaultdict(list)
    groups=defaultdict(dict)
    trajectory=defaultdict(list)
    for f in ('cells.jsonl','timing.jsonl'):
        for r in read(out,f):
            ident=plan.key(r)
            m,d,a,s,i=ident
            if ident in seen or ident not in needed or (d=='C')!=(f=='timing.jsonl'): raise ValueError(ident)
            seen.add(ident)
            checkpair(checks,r,issues)
            if d=='B' and 'predicted' in r:
                for j in r['predicted']:
                    diagnostics[m,'B','activation'].append(j is not None)
                    diagnostics[m,'B','correct_position_all'].append(j==r['b'])
                    if j is not None: diagnostics[m,'B','absolute_distance_when_active'].append(abs(j-r['b']))
            if d=='C' and 'fallback' in r: diagnostics[m,'C','list_fallback'].append(r['fallback'])
            if d=='E' and 'proof_lengths' in r:
                diagnostics[m,'E','fraction_proofs_truncated'].extend(n>r['proof_cap'] for n in r['proof_lengths'])
            if 'prefix_hits' in r and r.get('b',1)>1:
                diagnostics[m,d,a+'_prefix_match'].extend(r['prefix_hits'])
            if d=='T':
                assert set(r['conditions'])=={'donor',*plan.T_ARMS}
                assert len(r['trajectory'])==32
                trajectory[m].append(r['trajectory'])
            for arm,res in (r['conditions'] if d=='T' else {a:r}).items():
                for field in ('groups','relaxed'):
                    if field not in res: continue
                    raw=res[field]
                    h=valid(raw)
                    k=len(raw)
                    assert k==(16 if arm.endswith('_16') else 8) and all(0<=j<r['gold_count'] for j in h)
                    label=arm if field=='groups' else arm+'_relaxed'
                    strata=['all']
                    if 'b' in r: strata.append('late' if r['b']>1 else 'first')
                    if 'domain' in r: strata.append(r['domain'])
                    t=(100*len(h)/k,len(set(h)),100*len(set(h))/r['gold_count'],collision(h),r['seconds'],r['cost']['calls'],r['cost']['sequences'],r['cost']['tokens'])
                    for v in strata: stats[m,d,v,label].append(t)
                    if field=='groups': groups[m,d,i,s][arm]=raw
    status=dict(complete=(needed==seen and not checks),have=len(seen),need=len(needed),unpaired=len(checks),
                missing_by_level=dict(Counter(x[1] for x in needed-seen)),missing_examples=sorted(needed-seen)[:10])
    status['control_mismatches']=len(issues)
    if issues: print('CẢNH BÁO. Kiểm tra audit.json trước khi diễn giải so sánh cặp.',flush=True)
    (out/'audit.json').write_text(json.dumps(dict(control_mismatch_keys=issues,diagnostics=[dict(model=m,level=d,metric=n,value=mean(v),N=len(v)) for (m,d,n),v in sorted(diagnostics.items())]),indent=2))
    (out/'status.json').write_text(json.dumps(status,indent=2))
    levels=[]
    for (m,d,stratum,arm),vals in sorted(stats.items()):
        acc,ans,rec,col,sec,calls,seq,tok=zip(*vals)
        cc=[x for x in col if x is not None]
        levels.append(dict(model=m,level=d,stratum=stratum,arm=arm,batches=len(vals),accuracy_pct=mean(acc),answers=mean(ans),recall_pct=mean(rec),
                           collision_cond=mean(cc) if cc else '',eligible=len(cc),p50_sec=np.median(sec) if d!='T' else '',p90_sec=np.quantile(sec,.9) if d!='T' else '',
                           calls=mean(calls) if d!='T' else '',sequences=mean(seq) if d!='T' else '',tokens=mean(tok) if d!='T' else ''))
    save(out,'summary.csv',levels)
    traces=[]
    for m,vals in trajectory.items():
        for step,both in enumerate(np.mean(vals,axis=0),1):
            for stage,v in zip(('pre_top_p','post_top_p'),both):
                traces.append(dict(model=m,step=step,stage=stage,H=v[0],expH=v[1],stop=v[2],valid_mass=v[3],collision_given_mass=v[4]/v[5] if v[5] else '',share_nonzero=v[5]))
    save(out,'trajectory.csv',traces)
    contrasts=defaultdict(lambda:defaultdict(list))
    for (m,d,i,s),g in groups.items():
        item=plan.items().get(i,{})
        def add(name,val,unit=i):
            contrasts[m,d,name][unit].append(val)
        def diff(a,b,name=None,unit=i):
            if a in g and b in g: add(name or a+' - '+b,gap(g[a],g[b]),unit)
        if d in ('A','E','P-A'):
            if int(item['word'])>1:
                diff('hot_j','hot_j_plus_1','late j - next')
                diff('hot_j','lead','late j - lead')
                diff('hot_j','hot_first','late j - first')
            else: diff('hot_j','hot_first','early j - first')
        if d=='R':
            diff('hot_b','hot_b_plus_1')
            diff('hot_b','lead')
        if d=='B':
            for a in ('lead','hot_first'):
                q=groups.get((m,'A',i,s),{})
                if a in q: add('adaptive - '+a,gap(g['first_nontrivial'],q[a]),item['pair'])
        if d=='T':
            diff('early_visible','early_hidden')
            diff('early_visible','late_visible')
            diff('late_visible','late_hidden')
            diff('early_hidden','late_hidden')
        if d=='F':
            for where in ('first','entropy'): diff(where+'_beta2.5',where+'_beta0')
            for b in ('0','2.5'): diff('first_beta'+b,'entropy_beta'+b)
        if d in ('Q','P-Q','C'):
            for other in g:
                if other!='openfirst': diff('openfirst',other)
    pairs=defaultdict(dict)
    for i in plan.ids('A'):
        r=plan.items()[i]
        pairs[r['pair']][int(r['word'])>1]=i
    for m in plan.MODELS:
        for pair,p in pairs.items():
            for s in (1201,1301,1409):
                x,y=[groups.get((m,'A',p[v],s),{}) for v in (True,False)]
                if all('hot_j' in z and 'hot_first' in z for z in (x,y)):
                    u,v=[gap(z['hot_j'],z['hot_first']) for z in (x,y)]
                    contrasts[m,'A','interaction (late - early)'][pair].append((u[0]-v[0],u[1]*v[1]))
    rng=np.random.default_rng(2027)
    intervals=[]
    for (m,d,name),units in sorted(contrasts.items()):
        values=np.array([mean(x[0] for x in units[u]) for u in sorted(units)])
        sim=np.concatenate([rng.choice(values,(500,len(values))).mean(1) for _ in range(40)])
        low,high=np.quantile(sim,[.025,.975])
        intervals.append(dict(model=m,level=d,contrast=name,units=len(units),matched_delta=values.mean(),low=low,high=high,
                              informative=sum(x[1] for z in units.values() for x in z),batches=sum(map(len,units.values()))))
    save(out,'matched.csv',intervals)
    text=['# SCOUT','',f"Checkpoints {len(seen)} / {len(needed)}",'','|Model|Level|Arm|Acc %|#Ans|R@K %|','|---|---|---|---:|---:|---:|']
    for r in levels:
        if r['stratum']=='all':
            text.append('|{model}|{level}|{arm}|{accuracy_pct:.3f}|{answers:.3f}|{recall_pct:.3f}|'.format(**r))
    text.extend(['','See matched.csv for paired rarefaction and pointwise 95% bootstrap intervals. These are descriptive intervals, without multiplicity correction. C is the isolated timing run.'])
    (out/'BANG_SCOUT.md').write_text('\n'.join(text)+'\n')
    files=[out/n for n in ('cells.jsonl','timing.jsonl','pilot.txt','models.json','failed.json','audit.json','status.json','summary.csv','matched.csv','trajectory.csv','BANG_SCOUT.md','package.sha256')]
    files.extend([plan.D/'runs.csv',plan.D/'manifest.csv',Path('SHA256SUMS'),Path('HUONG_DAN.md')])
    files=[f for f in files if f.exists()]
    checksum=out/'RESULT_SHA256'
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1048576),b''): h.update(block)
        return h.hexdigest()
    checksum.write_text(''.join(f'{digest(f)}  {f.name}\n' for f in files))
    target=out/('ket_qua_scout.tar.gz' if status['complete'] else 'incomplete.tar.gz')
    tmp=target.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz',compresslevel=4) as t:
        for f in files+[checksum]: t.add(f,arcname=f.name)
    tmp.replace(target)
    if not status['complete']: raise SystemExit(f'CHƯA ĐỦ. Xem {out}/status.json, failed.json và workers.log. Chạy lại để tiếp tục.')
    print('XONG. Đã kiểm tra đủ. Lấy kết quả tại',target,flush=True)
if __name__=='__main__': main(sys.argv[1])

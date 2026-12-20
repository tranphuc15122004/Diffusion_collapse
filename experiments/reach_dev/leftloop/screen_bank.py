"""Evaluate label-free stopping rules from verified pre-action states, on Colab only."""
import json,os,hashlib,tarfile,runpy,sys,time,csv
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
here=Path(__file__).parent
base=Path('/content/pac18')
root=base/'lf19'
p=root/'bank404'
assert json.loads((p/'progress.json').read_text())['state']=='DONE'
bank=sorted((p/'records').glob('*.json'))
assert len(bank)==30
rows=[json.loads(f.read_text()) for f in bank]
assert len({r['id'] for r in rows})==30 and all(r['seed']==404 and r['verified_against_direct']==128 for r in rows)
design=json.loads((here/(sys.argv[1]+'_design.json')).read_text())
phase=design['phase']
assert phase==sys.argv[1]
if design.get('engine')=='record':
    from .record import recompose
    sources=['record.py','screen_bank.py']
else:
    assert 'engine' not in design
    from .replay import recompose
    sources=['replay.py','screen_bank.py','paired_action.py']
cfg={k:v for k,v in design.items() if k!='families'}
cfg['arms']={a:{**cfg['base'],**h} for hh in design['families'].values() for a,h in hh.items()}
assert sum(map(len,design['families'].values()))==len(cfg['arms'])
assert all(h.get('end',8)<=8 and h.get('start',0)>=0 and 0<=h['budget']<1 for h in cfg['arms'].values())
out=root/phase
cells=out/'cells'
cells.mkdir(exist_ok=True,parents=True)
version=hashlib.sha256(b''.join((here/f).read_bytes() for f in sources)+rows[0]['bank_version'].encode()).hexdigest()
meta=dict(plan=cfg,ver=version,device=json.loads((p/'config.json').read_text())['device'],model=rows[0]['revision'],
    evidence_hash=hashlib.sha256(b''.join(f.read_bytes() for f in bank)).hexdigest(),checked=sum(r['verified_against_direct'] for r in rows),
    sizes=[r['sequences'] for r in rows],peak_GiB=max(r['peak_GiB'] for r in rows),seconds=sum(r['seconds'] for r in rows))
if design.get('engine')=='record':
    assert meta['evidence_hash']==json.loads((root/'targets11/config.json').read_text())['evidence_hash']
def write(f,r):
    tmp=f.with_suffix('.pending')
    tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False))
    os.replace(tmp,f)
if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==meta
write(out/'config.json',meta)
print('BANK',meta['checked'],meta['peak_GiB'],meta['seconds'],meta['sizes'],flush=True)
tic=time.monotonic()
for a,h in cfg['arms'].items():
    for j,row in enumerate(rows):
        r=recompose(row,h)
        write(cells/f'404_{j:02}_{a}.json',dict(r,arm=a,ver=version,spec=h))
write(out/'progress.json',dict(state='DONE',n=len(list(cells.glob('*.json'))),time=time.time(),replay_seconds=time.monotonic()-tic))
os.environ['LF_AUDIT_PHASE']=phase
runpy.run_path(str(here/'audit.py'))
result=json.loads((out/'analysis/audit.json').read_text())['current']
promote={}
with (out/'analysis/review.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('family arm Acc Rec L dEH dRec dEHmin dRecmin switches vs_both A3 EH Recall gate'.split())
    for family,arms in design['families'].items():
        for a in arms:
            y=result['arms'][a];v=result['pairs'][a]
            d,e,t=v['det'],v['egi'],v['tlc10']
            A3=d['acc'][1]>=-.03 and d['rec'][0]>0
            E=e['eq'][0]>1e-10
            R=t['rec'][0]>1e-10
            ok=A3 and E and R
            if ok:promote[a]=cfg['arms'][a]
            w.writerow([family,a,*[round(float(n),5) for n in (100*y['acc'][0],100*y['rec'][0],100*d['acc'][1],e['eq'][0],100*t['rec'][0],e['loo_min'][2],100*t['loo_min'][1])],
                y['actions']['fired'],v['rcd05']['triple'] and v['v2']['triple'],A3,E,R,ok])
write(out/'analysis/promote.json',promote)
print('PASS',list(promote),flush=True)
with tarfile.open(base/(phase+'.tar.gz'),'w:gz') as tar:tar.add(out,arcname=phase)

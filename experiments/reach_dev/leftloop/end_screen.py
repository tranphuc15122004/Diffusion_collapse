"""Colab only. Honor a switch to one-seed screening in a live two-seed run."""
import json,os,signal,tarfile,time
from pathlib import Path
os.chdir('/content/pac18')
root=Path('lf19')
d=root/'targets'
plan=root/'plan.json'
cfg=json.loads(plan.read_text())
pid=int((root/'pid').read_text())
def check_worker():
    cmd=Path('/proc',str(pid),'cmdline').read_bytes()
    assert b'experiments.reach_dev.leftloop.run' in cmd and json.loads(plan.read_text())==cfg
check_worker()
assert cfg['phase']=='targets' and cfg['seeds']==[404,505]
new=json.loads(Path('/content/one_seed_plan.json').read_text())
assert new['phase']==cfg['phase'] and new['arms']==cfg['arms'] and new['seeds']==[404]
expected={d/'cells'/f'404_{j:02}_{a}.json' for j in range(30) for a in cfg['arms']}
print('Waiting for',len(expected),'batches on seed 404 only',pid,flush=True)
while not (d/'cells'/'404_29_T2lateCool.json').exists():
    check_worker()
    time.sleep(.25)
check_worker()
assert set((d/'cells').glob('*.json'))==expected
os.kill(pid,signal.SIGTERM)
def save(f,x):
    tmp=f.with_suffix('.amending')
    tmp.write_text(json.dumps(x,allow_nan=False))
    os.replace(tmp,f)
for f in expected:
    r=json.loads(f.read_text())
    assert r['seed']==404 and len(r['groups'])==8 and r['nfe']==32 and r['spec']==new['arms'][r['arm']]
conf=json.loads((d/'config.json').read_text())
assert conf['plan']==cfg
save(d/'initial_config.json',conf)
save(d/'config.json',dict(conf,plan=new))
save(plan,new)
save(d/'progress.json',dict(state='DONE',n=len(expected),total=len(expected),phase='targets',time=time.time(),
    amendment='Screen reduced from [404,505] to [404] before observing full seed 404. Seed 505 is gated.'))
with tarfile.open(d/'amended.tar.gz','w:gz',compresslevel=1) as ar:
    for f in [*sorted(expected),*d.glob('*.json')]:ar.add(f)
os.replace(d/'amended.tar.gz',d/'snapshot.tar.gz')
print('One-seed screen complete',len(expected),flush=True)

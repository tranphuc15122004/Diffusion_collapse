"""Use the project's six DEV seeds only for locked three-seed winners."""
from pathlib import Path
import json,hashlib,os,sys
root=Path('lf19')
phase='targets_adaptive_ca6all'
def read(p):return json.loads(p.read_text())
def freeze(p,obj):
    if p.exists():
        assert read(p)==obj,p
    else:
        tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
        os.replace(tmp,p)

def locked():
    arms={};sources={}
    for n in (10,11):
        p=root/f'targets_adaptive{n}'
        plan=read(p/'config.json')['plan']
        assert read(p/'progress.json')['state']=='DONE'
        assert plan['seeds']==[505,606]
        audit=read(p/'analysis/audit.json')
        assert audit['three']['n']==30
        for name,spec in plan['arms'].items():
            def ok(tag):
                pairs=audit[tag]['pairs'][name]
                return (pairs['det']['acc'][1]>=-.03 and pairs['det']['rec'][0]>0 and
                    pairs['egi']['eq'][0]>1.e-10 and pairs['tlc10']['rec'][0]>1.e-10)
            if not ok('three'):continue
            assert ok('screen404') and name not in arms
            assert spec==read(root/(p.name+'_dev')/'config.json')['plan']['arms'][name]
            arms[name]=spec;sources[name]=p.name
    assert arms
    return dict(phase=phase,arms=arms,seeds=[101,202,707],partners=['rcd05','v2'],sources=sources,
        aggregate=dict(three=[404,505,606],all=[101,202,404,505,606,707],
            excluding404=[101,202,505,606,707],new101=[101],new202=[202],new707=[707]))
def complete_partner(model,tok,proto,role,j,item):
    from .policy import sample
    mod=Path(__file__).parent
    files=[mod/'policy.py',mod.parent/'round2_policy.py',mod.parent/'rollout.py',
           Path('src/rcd_sampler.py'),Path('src/llada_sampler.py'),Path(__file__)]
    ver=hashlib.sha256(b''.join(a.read_bytes() for a in files)).hexdigest()
    fill=root/'v2fill707'
    (fill/'cells').mkdir(exist_ok=True,parents=True)
    freeze(fill/'config.json',dict(ver=ver,plan=dict(phase=fill.name,arms={'v2':None},seeds=[707])))
    dst=fill/'cells'/f'707_{j:02}_v2.json'
    if not dst.exists():
        if j==0:
            ref=read(root/'v2fill/cells/606_00_v2.json')
            check=sample(model,tok,proto,role,item,606,'v2',None)
            assert all(ref[k]==check[k] for k in ('id','ids','order','texts','groups','item_seed','revision','nfe'))
        r=sample(model,tok,proto,role,item,707,'v2',None)
        freeze(dst,dict(r,ver=ver,spec=None))
    ref=read(dst)
    assert ref['arm']=='v2' and ref['seed']==707 and ref['id']==item['id'] and ref['ver']==ver

def launch():
    import subprocess
    plan=locked()
    freeze(Path(phase+'.json'),plan)
    d=root/phase;d.mkdir(exist_ok=True)
    pid=d/'pid'
    if pid.exists() and Path('/proc/'+pid.read_text().strip()).exists():
        print('Active process',pid.read_text());return
    env=dict(os.environ,PYTHONPATH='/content/pac18/deps',HF_HUB_OFFLINE='1',
             USE_TF='0',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (d/'job.log').open('a') as log:
        p=subprocess.Popen([sys.executable,'-u','-m','experiments.reach_dev.leftloop.adaptive_compact',phase],
          env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    pid.write_text(str(p.pid));print('Started',p.pid,list(plan['arms']))
if __name__=='__main__':launch()

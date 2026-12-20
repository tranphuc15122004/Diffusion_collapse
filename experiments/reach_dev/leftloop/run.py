"""Runs only on a prepared Colab A100. Resume is checked by hash per arm."""
from pathlib import Path
import os,hashlib,tarfile,time,traceback,json,sys
from .. import rollout as base
from .policy import sample
from src.data_utils import load_protocol,load_frozen_dataset
from src.rcd_sampler import build_role_lookup_table
from src.model_loader import load_model_and_tokenizer
import torch

root=Path('lf19')
cfg=json.loads((root/'plan.json').read_text())
p=root/cfg['phase']
p.mkdir(exist_ok=True)
cells=p/'cells'
cells.mkdir(exist_ok=True)
mod=Path(__file__).parent
source=[mod/'policy.py',mod/'run.py',mod.parent/'rollout.py',mod.parent/'round2_policy.py',Path('src/rcd_sampler.py'),Path('src/llada_sampler.py')]
if any(h and h.get('pair') for h in cfg['arms'].values()):
    source.append(mod/'paired_action.py')
if any(h and h.get('record') for h in cfg['arms'].values()):
    source.extend([mod/'record.py',mod/'record_action.py'])
if any(h and 'fused' in h for h in cfg['arms'].values()):
    source.extend([mod/'fused.py',mod/'paired_action.py'])
if any(h and h.get('majority') for h in cfg['arms'].values()):
    source.append(mod/'defer_majority.py')
ver=hashlib.sha256(b''.join(f.read_bytes() for f in source)).hexdigest()
original_ver=hashlib.sha256(b''.join((mod/'original_run.py' if f==mod/'run.py' else f).read_bytes() for f in source)).hexdigest()
def save(f,d):
    temp=f.with_suffix('.tmp')
    temp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False))
    os.replace(temp,f)
def snap(state,**opts):
    n=len(list(cells.glob('*.json')))
    progress=dict(state=state,n=n,total=len(cfg['arms'])*30*len(cfg['seeds']),phase=cfg['phase'],time=time.time(),**opts)
    save(p/'progress.json',progress)
    with tarfile.open(p/'tmp.gz','w:gz',compresslevel=1) as ar:
        for f in [*cells.glob('*.json'),*p.glob('*.json')]:ar.add(f)
        if (p/'direct404').exists():ar.add(p/'direct404')
        for seed in ([606] if cfg.get('add_v2_606') else cfg.get('v2_extra',[])):
            fill=root/('v2fill' if seed==606 else f'v2fill{seed}')
            if (fill/'config.json').exists(): ar.add(fill)
    os.replace(p/'tmp.gz',p/'snapshot.tar.gz')
    print(progress,flush=True)
def main():
    test=dict(plan=cfg,ver=ver,model=base.REV,device=torch.cuda.get_device_name(),torch=torch.__version__)
    assert 'A100' in test['device'] and torch.cuda.is_bf16_supported()
    previous=None
    if (p/'config.json').exists():
        previous=json.loads((p/'config.json').read_text())
        assert all(previous[k]==test[k] for k in ('plan','model','torch'))
        assert previous['ver'] in (ver,original_ver) and 'A100' in previous['device']
        if previous['ver']!=ver:
            save(p/'original_config.json',previous)
        test['segments']=previous.get('segments',[[0,previous['device'],previous['ver']]])
        if (previous['device'],previous['ver'])!=(test['device'],ver):
            test['segments'].append([len(list(cells.glob('*.json'))),test['device'],ver])
    save(p/'config.json',test)
    snap('LOADING')
    proto=load_protocol('configs/r6_protocol.yaml')
    spec=proto['models']['llada_instruct']
    ids=set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items=load_frozen_dataset('coverageqa',allowed_ids=ids)
    assert {i['id'] for i in items}==ids and len(items)==30
    model,tok=load_model_and_tokenizer(spec['id'],proto,True,precision='bf16',revision=base.REV)
    table=build_role_lookup_table(tok,model.config.vocab_size,spec['stop_token_ids'],mask_token_id=spec['mask_token_id'],device=model.device)
    # Explicitly verify a device change on paired reference generations before continuing.
    if not (p/'replay.json').exists():
        checks=[]
        for j,name,folder in [(0,'rcd05','cells'),(1,'leftFloor','round2/cells'),(7,'rcd05','cells'),(13,'leftFloor','round2/cells')]:
            ref=json.loads((Path(folder)/f'101_{j:02}_{name}.json').read_text())
            new=sample(model,tok,proto,table,items[j],101,name,None)
            assert (ref['id'],ref['item_seed'])==(new['id'],new['item_seed'])
            checks.append(dict(id=ref['id'],arm=name,**{k:sum(x!=y for x,y in zip(ref[k],new[k])) for k in ['groups','texts','order','ids']}))
        save(p/'replay.json',dict(device=test['device'],checks=checks))
        print('REPLAY',checks,flush=True)
        assert not any(c['groups'] for c in checks)
    else:
        assert not any(c['groups'] for c in json.loads((p/'replay.json').read_text())['checks'])
    if any(h and h.get('pair') for h in cfg['arms'].values()) and not (p/'zero_budget.json').exists():
        checks=[]
        for j in (0,7,13):
            ref=json.loads((Path('round2/cells')/f'404_{j:02}_det.json').read_text())
            new=sample(model,tok,proto,table,items[j],404,'zero_budget',dict(pair=True,budget=0.))
            assert (ref['id'],ref['item_seed'])==(new['id'],new['item_seed'])
            checks.append(dict(id=ref['id'],**{k:sum(x!=y for x,y in zip(ref[k],new[k])) for k in ['groups','texts','order','ids']}))
        assert all(not sum(c[k] for k in ('groups','texts','order','ids')) for c in checks),checks
        save(p/'zero_budget.json',checks)
        print('ZERO_BUDGET',checks,flush=True)
    if cfg.get('replay_from'):
        checkpoint=p/'validated_404.json'
        checked=json.loads(checkpoint.read_text()) if checkpoint.exists() else []
        assert cfg['seeds']==[505,606]
        for name,h in cfg['arms'].items():
            assert h.get('record') or 'fused' in h
            for j,q in enumerate(items):
                if [name,j,8] in checked:continue
                prior=root/cfg['replay_from'][name]/'cells'/f'404_{j:02}_{name}.json'
                ref=json.loads(prior.read_text())
                assert ref['spec']==h and ref['id']==q['id']
                direct=sample(model,tok,proto,table,q,404,name,h)
                (p/'direct404').mkdir(exist_ok=True)
                save(p/'direct404'/prior.name,dict(direct,ver=ver,spec=h))
                trace=direct['fused_trace' if 'fused' in h else 'action_trace']
                steps=[next((t for t,row in enumerate(trace) if row[r][1]),-1) for r in range(8)]
                assert steps==ref['replay']['times'],(name,j,steps,ref['replay']['times'])
                assert all(ref[k]==direct[k] for k in ['ids','texts','order','groups','item_seed','revision']),(name,j)
                checked.append([name,j,8])
                save(checkpoint,checked)
                if j%5==4:snap('VALIDATING',matched=len(checked))
                print('MATCH',name,j,flush=True)
        assert len(checked)==len(cfg['arms'])*30
    for refseed in ([606] if cfg.get('add_v2_606') else cfg.get('v2_extra',[])):
        fill=root/('v2fill' if refseed==606 else f'v2fill{refseed}')
        (fill/'cells').mkdir(parents=True,exist_ok=True)
        meta=dict(test,plan=dict(phase=fill.name,seeds=[refseed],arms={'v2':None}))
        if (fill/'config.json').exists():assert json.loads((fill/'config.json').read_text())==meta
        save(fill/'config.json',meta)
        for j,q in enumerate(items):
            dst=fill/'cells'/f'{refseed}_{j:02}_v2.json'
            if dst.exists():
                prev=json.loads(dst.read_text())
                assert prev['id']==q['id'] and prev['ver']==ver and prev['arm']=='v2'
                continue
            row=sample(model,tok,proto,table,q,refseed,'v2',None)
            save(dst,dict(row,ver=ver,spec=None))
            if j%5==4:snap('REFERENCE',v2=j+1)
    for seed in cfg['seeds']:
        for j,q in enumerate(items):
            changed=False
            for name,h in cfg['arms'].items():
                f=cells/f'{seed}_{j:02}_{name}.json'
                if f.is_file():
                    r=json.loads(f.read_text())
                    assert r['ver'] in (ver,original_ver)
                    assert (r['id'],r['arm'],r['seed'],r['spec'])==(q['id'],name,seed,h)
                    continue
                r=sample(model,tok,proto,table,q,seed,name,h)
                assert len(r['groups'])==8 and r['nfe']==32
                save(f,dict(r,ver=ver,spec=h))
                print(f,r['groups'],round(r['seconds'],2),flush=True)
                changed=True
            if changed:snap('RUNNING',seed=seed,prompt=j)
    assert len(list(cells.glob('*.json')))==len(cfg['arms'])*30*len(cfg['seeds'])
    snap('DONE')
if __name__=='__main__':
    try: main()
    except BaseException:
        snap('FAILED',error=traceback.format_exc()[-1350:])
        raise

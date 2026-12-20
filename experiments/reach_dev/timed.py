"""Timing of the first lexical commitment. Standalone process on the Colab VM."""
import json
import hashlib
import os
import shutil
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import time, traceback
import torch
from . import rollout as base
from .compare import measures, contrast, summary
from . import rollout
from src import rcd_v2_sampler as v2
from src.data_utils import load_protocol, load_frozen_dataset
from src.model_loader import load_model_and_tokenizer
from src.rcd_sampler import build_role_lookup_table

RUN=Path('timed18')
ARMS=('decline','first1','first4')
REFS=('risk','v2','pac','rcd05','det','current','tlc10','m3','pl15','egi')
DRIVE=Path('/content/drive/MyDrive')
ARCHIVE=Path('timed18_backup')
RUN.mkdir(exist_ok=True)
(RUN/'cells').mkdir(exist_ok=True)
version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for name in ARMS:
    base.ARMS[name]=dict(rcd_v2_enable=True)

class Timing(base.Trace):
    def select(self,**kw):
        t=kw['step_idx']
        mask=kw['gen_mask']
        left=mask.long().argmax(1)
        self.aux={}
        def timing_score(sig,before,score_mode):
            b=torch.zeros_like(sig['c2'])
            if t>=8: return b
            rows=torch.arange(mask.size(0),device=mask.device)
            valid=before[rows,left] & mask[rows,left]
            mass=sig['ell'][rows,left].double()
            d=(mass.square()-sig['c2'][rows,left]).clamp_min(0.)
            fire=torch.zeros_like(valid)
            if self.arm=='decline':
                if self.previous is None:
                    peak=d
                else:
                    last,peak=self.previous
                    peak=torch.where(last==left,torch.maximum(peak,d),d)
                    fire=(last==left)&(peak>=.10)&(d<=.85*peak)&(d>=.05)&(mass>=.65)
                self.previous=(left,peak)
            else:
                peak=d
                fire=valid & (t==int(self.arm[-1]))
            b[rows,left]=(fire&valid).double()
            self.aux=dict(target=left,competition=d,peak=peak,lexical_mass=mass)
            return b
        with patch.object(v2,'compute_score_from_signals',timing_score),patch.object(v2,'solve_rcd_v2_dual_batch',base.pac_solve):
            out=base.official_selector(**kw)
        m=out['metrics']
        if t<8:
            for i in torch.where(m['activated'])[0].tolist():
                keys=['tv_vs_p','kl_vs_p','delta_g','lead_slot','mu_c','q_c','mu_rexact','exp_rexact','mu_a','q_a','primal_viol']
                self.events.append(dict(t=t,draw=i,**{k:m[k][i].item() for k in keys},
                                        **{k:x[i].item() for k,x in self.aux.items()}))
        return out

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False))
    tmp.replace(path)

def backup():
    if not DRIVE.is_dir(): return
    try:
        dest=DRIVE/'Diffusion_collapse'/'llada_timed_20261218'
        dest.mkdir(parents=True,exist_ok=True)
        for p in [*sorted((RUN/'cells').glob('*.json')), RUN/'config.json', RUN/'report.json', RUN/'progress.json',Path(__file__)]:
            if not p.exists(): continue
            f=dest/p.relative_to(RUN) if RUN in p.parents else dest/p.name
            if p.parent==RUN/'cells' and f.exists(): continue
            f.parent.mkdir(parents=True,exist_ok=True)
            tmp=f.with_suffix('.part')
            shutil.copyfile(p,tmp)
            os.replace(tmp,f)
        print('Drive backup',dest,flush=True)
    except Exception as e:
        print('Drive backup error',repr(e),flush=True)

def analyze():
    data={}
    for p in (RUN/'cells').glob('*.json'):
        r=json.loads(p.read_text())
        key=r['id'],r['seed']
        data.setdefault(key,{})[r['arm']]=r
    complete={k:v for k,v in data.items() if set(v)==set(ARMS)}
    if not complete: return
    for p in Path('cells').glob('*.json'):
        r=json.loads(p.read_text())
        key=r['id'],r['seed']
        if key in complete and r['arm'] in REFS:
            assert r['revision']==base.REV and r['item_seed']==complete[key]['decline']['item_seed']
            complete[key][r['arm']]=r
    report=dict(n=len(complete),arms={},comparisons={})
    for arm in ARMS+REFS:
        report['arms'][arm]=summary({k:measures(d[arm]) for k,d in sorted(complete.items())})
        report['arms'][arm]['steps']=dict(Counter(e['t'] for d in complete.values() for e in d[arm]['events']))
        if arm in ARMS:
            for ref in ('first1','first4','risk','pac','v2','rcd05','det'):
                if arm==ref: continue
                pairs={k:contrast(d[arm],d[ref]) for k,d in sorted(complete.items())}
                report['comparisons'][arm+'-'+ref]=summary(pairs)
                report['comparisons'][arm+'-'+ref]['by_seed']={s:summary({k:d for k,d in pairs.items() if k[1]==s}) for s in sorted(set(k[1] for k in pairs))}
    save(RUN/'report.json',report)

def main():
    proto=load_protocol('configs/r6_protocol.yaml')
    spec=proto['models']['llada_instruct']
    ids=set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items=load_frozen_dataset('coverageqa',allowed_ids=ids)
    assert len(items)==30 and {r['id'] for r in items}==ids
    save(RUN/'config.json',dict(version=version,revision=base.REV,arms=ARMS,refs=REFS,seeds=[101,202],nfe=32,k=8,
        thresholds=dict(peak=.10,ratio=.85,floor=.05,mass=.65),device=torch.cuda.get_device_name()))
    model,tok=load_model_and_tokenizer(spec['id'],proto,True,precision='bf16',revision=base.REV)
    table=build_role_lookup_table(tok,model.config.vocab_size,spec['stop_token_ids'],mask_token_id=spec['mask_token_id'],device=model.device)
    with patch.object(rollout,'Trace',Timing):
        for seed in (101,202):
            for index,item in enumerate(items):
                for arm in ARMS:
                    path=RUN/'cells'/f'{seed}_{index:02}_{arm}.json'
                    if path.exists():
                        old=json.loads(path.read_text())
                        if (old['id'],old['arm'],old['seed'],old['version']) != (item['id'],arm,seed,version): raise RuntimeError('Version mismatch')
                        continue
                    row=base.rollout(model,tok,proto,table,item,seed,arm)
                    row['version']=version
                    save(path,row)
                    print(path,len(row['events']),row['groups'],flush=True)
                if index%5==0 or index==29: analyze()
                save(RUN/'progress.json',dict(state='RUNNING',cells=len(list((RUN/'cells').glob('*.json'))),total=180,at=time.time()))
                backup()
    analyze()
    save(RUN/'progress.json',dict(state='COMPLETE',cells=180,total=180,at=time.time()))
    backup()
    print('COMPLETE',flush=True)

if __name__=='__main__':
    try:
        main()
    except BaseException:
        save(RUN/'progress.json',dict(state='FAILED',cells=len(list((RUN/'cells').glob('*.json'))),error=traceback.format_exc()))
        backup()
        raise

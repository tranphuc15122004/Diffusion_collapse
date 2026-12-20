"""Ablate timing and the lexical floor, then compare on fresh sampling noise on the same DEV items."""
import hashlib,json,os,time,tarfile,traceback
from collections import defaultdict
from pathlib import Path
from statistics import mean
from . import rollout as base
from . import sweep_policy
from .round2_policy import SCHEDULES,sample
from .compare import measures,contrast,summary
from src.data_utils import load_protocol,load_frozen_dataset
from src.rcd_sampler import build_role_lookup_table
from src.model_loader import load_model_and_tokenizer

root=Path('round2')
dest=Path('/content/drive/MyDrive/Diffusion_collapse/llada_round2_20261218')
root.mkdir(exist_ok=True)
(root/'cells').mkdir(exist_ok=True)
files=[Path(__file__).parent/(m+'.py') for m in ('round2','round2_policy','rollout','policy','sweep_policy','timed','compare')]
ver=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
REFS=['risk','det','rcd05','v2','first4','floorDelay']
RULE='DEV 101, 202. Trong mỗi nhóm chọn tối đa một cấu hình, yêu cầu ΔAccuracy so với Det ≥ −3 điểm phần trăm và ΔEqual-hit so với Risk > 0, ưu tiên Recall@8 rồi Accuracy. Chạy lại các cấu hình được chọn và 6 mốc so sánh trên seed 404, 505. Đây vẫn là 30 câu DEV cũ.'
def save(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False,ensure_ascii=False) if not isinstance(d,str) else d)
    tmp.replace(p)
def sync(stage,**kw):
    save(root/'progress.json',dict(stage=stage,time=time.time(),n=len(list((root/'cells').glob('*.json'))),**kw))
    with tarfile.open(root/'tmp.tgz','w:gz',compresslevel=2) as f:
        for p in sorted((root/'cells').glob('*.json')): f.add(p)
        for p in [*root.glob('*.json'),*root.glob('*.md')]: f.add(p)
        for p in files: f.add(p,arcname='experiments/reach_dev/'+p.name)
    os.replace(root/'tmp.tgz',root/'checkpoint.tar.gz')
    if dest.parent.parent.is_dir():
        try:
            dest.mkdir(parents=True,exist_ok=True)
            for name in ['checkpoint.tar.gz','RESULTS.md','progress.json','selection.json','config.json','report.json']:
                if (root/name).exists():
                    tmp=dest/(name+'.tmp')
                    tmp.write_bytes((root/name).read_bytes())
                    os.replace(tmp,dest/name)
        except Exception as e:print('Drive sync error',repr(e),flush=True)
def read():
    d=defaultdict(dict)
    for folder in ('cells','timed18/cells','sweep18/cells','round2/cells'):
        for p in sorted(Path(folder).glob('*.json')):
            r=json.loads(p.read_text())
            assert r['revision']==base.REV and r['nfe']==32 and len(r['groups'])==8
            if folder.startswith('round2'): assert r['version']==ver
            k=r['id'],r['seed']
            assert r['arm'] not in d[k]
            d[k][r['arm']]=r
    return d
def describe(rows,arms,seeds):
    complete={k:v for k,v in sorted(rows.items()) if k[1] in seeds and set(v)>=set(arms)}
    if not complete: return None
    for k,v in complete.items():
        assert len({(r['item_seed'],r['gold_count']) for r in v.values()})==1
    tab={'n':len(complete),'arms':{},'pairs':{},'seeds':seeds}
    for name in arms:
        tab['arms'][name]=summary({k:measures(v[name]) for k,v in complete.items()})['metrics']
        tab['pairs'][name]={}
        for ref in REFS:
            delta={k:contrast(v[name],v[ref]) for k,v in complete.items()}
            tab['pairs'][name][ref]=summary(delta)['metrics']
    return tab

def publish(rows,locked):
    lines=['# Vòng 2 · LLaDA · CoverageQA DEV','',RULE,'']
    reports={}
    for label,arms,seeds in [('Sàng lọc',REFS+list(SCHEDULES)+[a for a in sweep_policy.ARMS if a not in REFS],[101,202]),
                            ('Kiểm tra trên seed mới',list(dict.fromkeys(REFS+locked)),[404,505])]:
        r=describe(rows,arms,seeds)
        if not r:continue
        reports[label]=r
        lines.extend([f"## {label} · {r['n']}/60 cặp câu và seed",'','| Phương pháp | Accuracy | Recall@8 | Nhóm đúng | ΔEqual-hit so với Risk | ΔAccuracy so với Det (điểm %) |','|---|---:|---:|---:|---:|---:|'])
        for a,x in sorted(r['arms'].items(),key=lambda i:-i[1]['recall8']['mean']):
            def fmt(b,k,m):
                z=r['pairs'][a][b][k]
                return f"{m*z['mean']:+.3f} [{m*z['ci95'][0]:+.3f}, {m*z['ci95'][1]:+.3f}]"
            lines.append(f"| {a} | {x['accuracy']['mean']:.2%} | {x['recall8']['mean']:.3%} | {x['correct_groups']['mean']:.3f} | {fmt('risk','equal_hit',1)} | {fmt('det','accuracy',100)} |")
        lines.append('')
    if reports:
        save(root/'report.json',reports)
        save(root/'RESULTS.md','\n'.join(lines))
def main():
    if (root/'config.json').exists():
        assert json.loads((root/'config.json').read_text())['version']==ver
    save(root/'config.json',dict(version=ver,rule=RULE,refs=REFS,new=SCHEDULES,screen=[101,202],replicate=[404,505]))
    sync('WAITING')
    while True:
        prior=json.loads(Path('sweep18/progress.json').read_text())
        if prior['state']=='COMPLETE' and prior['cells']==960: break
        if prior['state'] in ('FAILED','INCOMPLETE'):raise RuntimeError(str(prior))
        time.sleep(12)
    proto=load_protocol('configs/r6_protocol.yaml')
    spec=proto['models']['llada_instruct']
    ids=set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items=load_frozen_dataset('coverageqa',allowed_ids=ids)
    assert len(items)==len(ids)==30
    rows=read()
    assert sum(k[1] in (101,202) for k in rows)==60
    assert all(set(REFS+list(sweep_policy.ARMS))<=set(v) for k,v in rows.items() if k[1] in (101,202))
    model,tok=load_model_and_tokenizer(spec['id'],proto,True,precision='bf16',revision=base.REV)
    table=build_role_lookup_table(tok,model.config.vocab_size,spec['stop_token_ids'],mask_token_id=spec['mask_token_id'],device=model.device)
    def phase(arms,seeds,stage,locked):
        for seed in seeds:
            for j,q in enumerate(items):
                group=rows[q['id'],seed]
                for name in arms:
                    if name in group: continue
                    r=sample(model,tok,proto,table,q,seed,name)
                    r['version']=ver
                    group[name]=r
                    save(root/'cells'/f'{seed}_{j:02}_{name}.json',r)
                    print(stage,seed,j,name,r['groups'],flush=True)
                if j in (0,9,19,29): publish(rows,locked)
                sync(stage,seed=seed,prompt=j)
    phase(list(SCHEDULES),[101,202],'SCREEN',[])
    locked=[]
    for pool in (list(sweep_policy.ARMS),list(SCHEDULES)):
        scores={}
        for a in pool:
            vals=[v for k,v in rows.items() if k[1] in (101,202)]
            da=mean(contrast(v[a],v['det'])['accuracy'] for v in vals)
            eq=mean(contrast(v[a],v['risk'])['equal_hit'] for v in vals)
            if da>=-.03 and eq>0:scores[a]=(mean(measures(v[a])['recall8'] for v in vals),da)
        if scores: locked.append(sorted(scores,key=lambda a:(-scores[a][0],-scores[a][1],a))[0])
    if (root/'selection.json').exists(): assert json.loads((root/'selection.json').read_text())['names']==locked
    save(root/'selection.json',dict(names=locked,rule=RULE))
    phase(list(dict.fromkeys(REFS+locked)),[404,505],'REPLICATE',locked)
    publish(rows,locked)
    sync('COMPLETE',selected=locked)
if __name__=='__main__':
    try:main()
    except BaseException:
        sync('FAILED',error=traceback.format_exc()[-1200:])
        raise

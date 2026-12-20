"""Second stage on the VM. All methods see the same two seeds, never labels during sampling."""
import os
import json
import time
import tarfile
import hashlib
from pathlib import Path
from collections import Counter
import traceback
import torch
from .sweep_policy import ARMS, FLOORS, DESCRIPTIONS, generate
from .rollout import REV
from .compare import summary, contrast, measures
from src.data_utils import load_protocol,load_frozen_dataset
from src.model_loader import load_model_and_tokenizer
from src.rcd_sampler import build_role_lookup_table

root=Path('sweep18')
drive=Path('/content/drive/MyDrive/Diffusion_collapse/llada_methods_20261218')
root.mkdir(exist_ok=True)
(root/'cells').mkdir(exist_ok=True)
base=Path(__file__).parent
srcs=[base/(n+'.py') for n in ('sweep','sweep_policy','rollout','compare','policy','timed')]
version=hashlib.sha256(b''.join(p.read_bytes() for p in srcs)).hexdigest()
REFS=('first4','first1','decline','pac','v2','risk','rcd05','det','m3','pl15','egi','tlc10','current')
SEEDS=(101,202)
COUNT=30*len(ARMS)*len(SEEDS)
RULE='Trên seed 101, giữ cấu hình có ΔAccuracy so với Det ≥ −3 điểm % và ΔEqual-hit so với Risk > 0. Xếp theo Recall@8, sau đó theo Accuracy. Theo dõi tối đa ba cấu hình dẫn đầu trên seed 202. Đây là sàng lọc DEV, không phải kiểm định trên tập mới.'
def write(path,blob):
    t=path.with_suffix(path.suffix+'.tmp')
    t.write_bytes(blob)
    os.replace(t,path)
def save(path,d):
    write(path,json.dumps(d,ensure_ascii=False,allow_nan=False).encode())
def sync(names):
    try:
        if not drive.parent.parent.is_dir(): return
        drive.mkdir(exist_ok=True,parents=True)
        for name in names:
            if (root/name).is_file():
                write(drive/name,(root/name).read_bytes())
    except Exception as e:
        print('Drive error',repr(e),flush=True)
def archive():
    with tarfile.open(root/'checkpoint.tmp','w:gz',compresslevel=2) as f:
        for p in sorted((root/'cells').glob('*.json')):
            f.add(p,arcname=str(p))
        for p in srcs:
            f.add(p,arcname='experiments/reach_dev/'+p.name)
        for p in (root/'config.json',root/'progress.json',root/'selection.json',root/'report.json',root/'RESULTS.md'):
            if p.exists(): f.add(p,arcname=str(p))
    os.replace(root/'checkpoint.tmp',root/'checkpoint.tar.gz')
    sync(['config.json','checkpoint.tar.gz','report.json','selection.json','RESULTS.md','progress.json'])

def load_rows():
    by={}
    for path in [*Path('cells').glob('*.json'),*Path('timed18/cells').glob('*.json'),*(root/'cells').glob('*.json')]:
        r=json.loads(path.read_text())
        if r['revision']!=REV or r['nfe']!=32 or len(r['groups'])!=8:
            raise ValueError(path)
        if r['arm'] in ARMS and r['version']!=version: raise ValueError(path)
        k=r['id'],r['seed']
        if r['arm'] in by.setdefault(k,{}): raise ValueError('Duplicate '+str(path))
        by[k][r['arm']]=r
    return by

def report():
    raw=load_rows()
    rows={k:v for k,v in sorted(raw.items()) if set(ARMS+REFS)<=set(v)}
    if not rows: return
    if not all(len({(r['item_seed'],r['gold_count']) for r in v.values()})==1 for v in rows.values()):
        raise ValueError('Unmatched seed or gold')
    data={'count':len(rows),'arms':{},'comparisons':{},'by_seed':{}}
    for a in ARMS+REFS:
        data['arms'][a]=summary({k:measures(v[a]) for k,v in rows.items()})
        data['arms'][a]['steps']=dict(Counter(e['t'] for v in rows.values() for e in v[a]['events']))
        for b in ('det','risk','first4','pac','v2','rcd05'):
            paired={k:contrast(v[a],v[b]) for k,v in rows.items()}
            data['comparisons'][a+'-'+b]=summary(paired)
        for seed in SEEDS:
            sub=[v for k,v in rows.items() if k[1]==seed]
            if not sub: continue
            scores=[measures(v[a]) for v in sub]
            stats={key:sum(m[key] for m in scores)/len(sub) for key in ('accuracy','recall8','correct_groups')}
            stats['n']=len(sub)
            stats['acc_det']=sum(contrast(v[a],v['det'])['accuracy'] for v in sub)/len(sub)
            stats['eq_risk']=sum(contrast(v[a],v['risk'])['equal_hit'] for v in sub)/len(sub)
            data['by_seed'].setdefault(seed,{})[a]=stats
    if data['by_seed'][101]['det']['n']==30 and not (root/'selection.json').exists():
        s=data['by_seed'][101]
        chosen=[a for a in ARMS if s[a]['acc_det']>=-.03 and s[a]['eq_risk']>0]
        chosen.sort(key=lambda a:(-s[a]['recall8'],-s[a]['accuracy'],a))
        save(root/'selection.json',{'rule':RULE,'chosen':chosen[:3],'seed101':s})
    save(root/'report.json',data)
    lines=['# LLaDA · CoverageQA DEV · Mở rộng phương pháp','',
           f"Đã đối chiếu {len(rows)}/60 cặp câu × seed có đủ kết quả cho 29 cấu hình. Mỗi cặp gồm 8 lượt sinh cho mỗi cấu hình. Bước đầu tiên được đánh số 0.",
           '',RULE,'','| Cấu hình | Accuracy | Recall@8 | Nhóm đúng | ΔAccuracy so với Det (điểm %) | ΔEqual-hit so với Risk |','|---|---:|---:|---:|---:|---:|']
    for a,s in sorted(data['arms'].items(),key=lambda pair:-pair[1]['metrics']['recall8']['mean']):
        m=s['metrics']
        def fmt(b,key,scale):
            x=data['comparisons'][a+'-'+b]['metrics'][key]
            return f"{scale*x['mean']:+.3f} [{scale*x['ci95'][0]:+.3f}, {scale*x['ci95'][1]:+.3f}]"
        lines.append(f"| {a} | {m['accuracy']['mean']:.2%} | {m['recall8']['mean']:.3%} | {m['correct_groups']['mean']:.3f} | {fmt('det','accuracy',100)} | {fmt('risk','equal_hit',1)} |")
    lines+=['','CI 95% theo prompt, 5.000 lần bootstrap. Hai seed dùng lại cùng 30 câu. Chưa hiệu chỉnh đa so sánh. Các bản floor dùng sàn RCD v1 nhiều bước, khác ngân sách can thiệp của các bản một bước.','']
    if (root/'selection.json').exists():
        chosen=json.loads((root/'selection.json').read_text())['chosen']
        lines+=['## Ứng viên đã khóa trên seed 101','',', '.join(chosen) or 'Không có ứng viên đạt điều kiện.','']
        for name in chosen:
            for s,entry in data['by_seed'].items():
                m=entry[name]
                lines.append(f"- {name}, seed {s}, {m['n']} câu, Recall@8 {m['recall8']:.3%}, ΔAccuracy so với Det {m['acc_det']*100:+.2f} điểm %, ΔEqual-hit so với Risk {m['eq_risk']:+.3f}.")
    lines+=['','## Cấu hình thử nghiệm','']+[f'- {a} — {d}' for a,d in DESCRIPTIONS.items()]
    write(root/'RESULTS.md',('\n'.join(lines)+'\n').encode())

def progress(state,**fields):
    save(root/'progress.json',dict(state=state,cells=len(list((root/'cells').glob('*.json'))),total=COUNT,version=version,at=time.time(),**fields))
    sync(['progress.json'])

def main():
    old=root/'config.json'
    if old.exists() and json.loads(old.read_text())['version']!=version: raise ValueError('Version mismatch')
    save(old,dict(version=version,model=REV,arms=DESCRIPTIONS,refs=REFS,seeds=SEEDS,rule=RULE,
                  tokens=64,steps=32,k=8,temperature=.6,top_p=.95,rank_top_p=False))
    progress('WAITING_FOR_TIMED')
    sync(['config.json'])
    while True:
        stage=json.loads(Path('timed18/progress.json').read_text())
        if stage['state']=='COMPLETE': break
        if stage['state']=='FAILED': raise RuntimeError('Prior run failed')
        time.sleep(12)
    assert len(list(Path('timed18/cells').glob('*.json')))==180
    progress('LOADING')
    proto=load_protocol('configs/r6_protocol.yaml')
    spec=proto['models']['llada_instruct']
    ids=set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items=load_frozen_dataset('coverageqa',allowed_ids=ids)
    assert len(items)==30 and {i['id'] for i in items}==ids
    model,tok=load_model_and_tokenizer(spec['id'],proto,True,precision='bf16',revision=REV)
    table=build_role_lookup_table(tok,model.config.vocab_size,spec['stop_token_ids'],mask_token_id=spec['mask_token_id'],device=model.device)
    failures=[]
    for seed in SEEDS:
        for index,item in enumerate(items):
            for arm in ARMS:
                dest=root/'cells'/f'{seed}_{index:02}_{arm}.json'
                if dest.exists():
                    r=json.loads(dest.read_text())
                    assert (r['version'],r['seed'],r['id'],r['arm'])==(version,seed,item['id'],arm)
                    continue
                try:
                    row=generate(model,tok,proto,table,item,seed,arm)
                    row['version']=version
                    save(dest,row)
                    print(dest,row['groups'],round(row['seconds'],2),flush=True)
                except Exception:
                    failures.append([dest.name,traceback.format_exc()])
                    save(root/'errors.json',failures)
                    sync(['errors.json'])
                    print('Failed',dest,failures[-1][1][-450:],flush=True)
                    if len(failures)>=4: raise
            progress('RUNNING',seed=seed,index=index,failures=len(failures))
            if index==0 or (index+1)%3==0: report()
            archive()
    report()
    progress('COMPLETE' if not failures else 'INCOMPLETE',failures=len(failures))
    archive()
    print('Finished',flush=True)

if __name__=='__main__':
    try: main()
    except BaseException:
        progress('FAILED',error=traceback.format_exc()[-1200:])
        raise

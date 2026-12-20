"""Colab BF16. Cache all eight possible single changes and the matched Det.
No oracle: policies access only pre-action statistics from the Det path.
"""
from pathlib import Path
import gc,json,hashlib,tarfile,time,traceback,os
import torch
from . import paired_action as pa
from .. import rollout as b
from src.rcd_sampler import build_role_lookup_table
from src.model_loader import load_model_and_tokenizer
from src.data_utils import load_protocol,load_frozen_dataset
from .replay import recompose

base=Path('lf19')
plan=json.loads((Path(__file__).parent/'bank404.json').read_text())
assert plan['seeds']==[404] and plan['steps']==8
root=base/plan['phase']
records=root/'records'
records.mkdir(parents=True,exist_ok=True)
src=Path(__file__).parent
ver=hashlib.sha256(b''.join((src/f).read_bytes() for f in ['bank.py','paired_action.py','replay.py','../rollout.py'])+Path('src/llada_sampler.py').read_bytes()).hexdigest()
def save(f,d):
    tmp=f.with_suffix('.pending')
    tmp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False))
    os.replace(tmp,f)

def snap(state,**kw):
    rows=sorted(records.glob('*.json'))
    rec=dict(state=state,phase=plan['phase'],n=len(rows),total=30,time=time.time(),**kw)
    save(root/'progress.json',rec)
    with tarfile.open(root/'tmp.tar.gz','w:gz',compresslevel=1) as ar:
        for file in [*rows,*root.glob('*.json')]: ar.add(file)
    os.replace(root/'tmp.tar.gz',root/'snapshot.tar.gz')
    print(rec,flush=True)

def frame(p,prev,m,det,left,valid,role,gen):
    r=torch.arange(8,device=p.device)
    l=left[:8]
    now=p[r,l].float()
    other=p[r,det[:8,0]].float()
    vals,idx=(now*role.lex_mask.float()).topk(32,dim=-1)
    old=vals if prev is None else prev[r,l].gather(1,idx)
    h=torch.minimum(vals,old)
    tv=torch.zeros_like(vals[:,0]) if prev is None else (now-prev[r,l]).abs().sum(-1)/2
    g=(1-now.square().sum(1)).clamp(0,1)
    g2=(1-other.square().sum(1)).clamp(0,1)
    diff=(m[r,det[:8,1]]-m[r,l]).clamp_min(0)
    u=torch.rand((8,1),dtype=torch.double,device=p.device,generator=gen)
    return torch.cat([u,torch.stack([valid[:8],l,diff,torch.minimum(g,g2),tv,m[r,l],g,g2],1).double(),
                      vals.double(),h.double()],1).cpu().tolist()

@torch.inference_mode()
def pack(model,tok,role,item,prompt,seed,choices,fast):
    device=model.device
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    gen=torch.Generator(device=device).manual_seed(seed ^ 0x6A09E667)
    n=8*len(choices)
    enc=tok([prompt]*n,return_tensors='pt',padding=True)
    assert enc['attention_mask'].all()
    x=torch.cat([enc['input_ids'].to(device),torch.full((n,64),126336,dtype=torch.long,device=device)],1)
    steps=torch.zeros(n,64,dtype=torch.long,device=device)
    branch=torch.tensor(choices,device=device).repeat_interleave(8)
    prev=None
    stats=[]
    stop=torch.tensor(role.stop_ids,device=device,dtype=x.dtype)
    assert set(role.stop_ids)=={126081,126348}
    for t in range(32):
        gx=x[:,-64:]
        mask=gx==126336
        out=model(x,attention_mask=None,use_cache=False)
        logits=out.logits[:,-64:,:].float()
        del out
        logits[:,:,126336]=-torch.inf
        m=(logits/.6).softmax(-1).max(-1).values
        rank=m.masked_fill(~mask,-torch.inf)
        det=torch.stack([row.topk(2).indices for row in rank])
        left=mask.long().argmax(1)
        valid=~(det==left[:,None]).any(1) & ~((torch.arange(64,device=device)[None,:]<left[:,None])&torch.isin(gx,stop)).any(1)
        fire=(branch==t)&valid
        picked=det.clone()
        picked[:,1]=torch.where(fire,left,picked[:,1])
        state=torch.cuda.get_rng_state()
        for i in range(0,n,8):
            sl=slice(i,i+8)
            w=logits[sl]/.6
            if not fast or (i==0 and choices[0]==-1 and t<8):
                probs=b.llada._top_p_logits(w,.95).softmax(-1)
            else:
                # Only two token proposals can be read. Keep the original shape
                # of the categorical random array to preserve common random numbers.
                ix=torch.arange(8,device=device)[:,None]
                probs=torch.zeros_like(w)
                probs[:,:,0]=1.
                probs[ix,picked[sl]]=b.llada._top_p_logits(w[ix,picked[sl]],.95).softmax(-1)
            if i==0 and choices[0]==-1 and t<8:
                stats.append(frame(probs,prev,m,det,left,valid,role,gen))
                prev=probs
            torch.cuda.set_rng_state(state)
            ids=torch.distributions.Categorical(probs=probs).sample()
            gx[sl].scatter_(1,picked[sl],ids.gather(1,picked[sl]))
            steps[sl].scatter_(1,picked[sl],t+1)
            del probs,ids,w
        del logits
    assert not (gx==126336).any()
    result={}
    for j,branch_id in enumerate(choices):
        ids=gx[8*j:8*j+8].cpu().tolist()
        texts=[b.strip_generation_text(b.llada.decode_ids_clipped_at_stop(tok,r,tuple(role.stop_ids),skip_special_tokens=True),'coverageqa') for r in ids]
        groups=[b.match_coverageqa_group(v,item['answers'],item.get('category')) for v in texts]
        result[str(branch_id)]=dict(ids=ids,texts=texts,groups=groups,order=steps[8*j:8*j+8].cpu().tolist())
    return result,stats

def cache_one(model,tok,role,proto,item,j,size,fast):
    ref=json.loads(Path(f'round2/cells/404_{j:02}_det.json').read_text())
    assert ref['id']==item['id'] and ref['revision']==b.REV
    prompt=b.format_prompt(item,proto,mode='unified_fewshot',tokenizer=tok)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic=time.monotonic()
    branches={}
    allchoices=list(range(-1,8))
    for start in range(0,9,size):
        vals,tr=pack(model,tok,role,item,prompt,ref['item_seed'],allchoices[start:start+size],fast)
        branches.update(vals)
        if start==0:stats=tr
    torch.cuda.synchronize()
    row={k:ref[k] for k in ['id','seed','revision','item_seed','gold_count','nfe']}
    row.update(branches=branches,stats=stats,bank_version=ver,seconds=time.monotonic()-tic,
               peak_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
               sequences=8*size,fast=fast)
    checks=0
    for field in ('ids','order','texts','groups'):
        if ref[field]!=branches['-1'][field]:raise ValueError(('Det disagreement',item['id'],field))
    for phase in plan['validate']:
        cfg=json.loads((base/phase/'config.json').read_text())['plan']
        for name,spec in cfg['arms'].items():
            direct=json.loads((base/phase/'cells'/f'404_{j:02}_{name}.json').read_text())
            new=recompose(row,spec)
            assert direct['id']==item['id'] and direct['item_seed']==row['item_seed']
            for k in ('ids','order','texts','groups'):
                if direct[k]!=new[k]:raise ValueError(('direct disagreement',name,item['id'],k))
            direct_steps=[next((t for t,v in enumerate(direct['action_trace']) if v[r][1]),-1) for r in range(8)]
            if new['replay']['times']!=direct_steps:raise ValueError(('branch disagreement',name,item['id']))
            checks+=8
    row['verified_against_direct']=checks
    return row

def main():
    assert 'A100' in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(1)
    cfg=dict(bank_version=ver,device=torch.cuda.get_device_name(),torch=torch.__version__,plan=plan,revision=b.REV)
    if (root/'config.json').exists():assert json.loads((root/'config.json').read_text())['bank_version']==ver
    save(root/'config.json',cfg)
    snap('LOADING')
    proto=load_protocol('configs/r6_protocol.yaml')
    ids=set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items=load_frozen_dataset('coverageqa',allowed_ids=ids)
    assert len(items)==30
    spec=proto['models']['llada_instruct']
    model,tok=load_model_and_tokenizer(spec['id'],proto,True,precision='bf16',revision=b.REV)
    table=build_role_lookup_table(tok,model.config.vocab_size,spec['stop_token_ids'],mask_token_id=spec['mask_token_id'],device=model.device)
    modes=[(9,True),(6,True),(3,True),(1,True),(1,False)]
    idx=0
    for j,item in enumerate(items):
        path=records/f'{j:02}.json'
        if path.exists():
            obj=json.loads(path.read_text())
            assert obj['id']==item['id'] and obj['bank_version']==ver
            continue
        # This process can run alongside the direct references. It may use
        # their outcomes only as a consistency check after computing the policy.
        while not (base/'targets7'/'cells'/f'404_{j:02}_B90cap45.json').is_file():
            time.sleep(4)
        while True:
            try:
                record=cache_one(model,tok,table,proto,item,j,*modes[idx])
                break
            except (torch.cuda.OutOfMemoryError,ValueError) as err:
                print('REDUCE',j,modes[idx],str(err)[:180],flush=True)
                if idx+1==len(modes):raise
                idx+=1
            gc.collect()
            torch.cuda.empty_cache()
        save(path,record)
        snap('RUNNING',j=j,batch=record['sequences'],peak=record['peak_GiB'],secs=record['seconds'],checked=record['verified_against_direct'])
    snap('DONE')
if __name__=='__main__':
    try:main()
    except BaseException:
        snap('FAILED',error=traceback.format_exc()[-1200:])
        raise

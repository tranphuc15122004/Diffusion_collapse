"""A100-only paired inference for frozen single-action rules.
Compute identical token noise across policies, never share token predictions.
Verify the Det control on every prompt and all cached 404 sequences before 505.
"""
import sys,os,time,traceback,json,hashlib,tarfile
from pathlib import Path
import torch,numpy as np
from .adaptive import Evidence
from .adaptive_eos import Crossing,probes
from .adaptive_records import Records
from .adaptive_spread import Spread
from .adaptive_opt import Policy
from .adaptive_opt_coverage import Coverage
from .. import rollout as b

mod=Path(__file__).parent
root=Path('lf19')
read=lambda p:json.loads(p.read_text())
phase=sys.argv[1]
extend_ca=phase=='targets_adaptive_ca6all'
timebank=phase=='clock404'
pilot=phase=='eos404' or timebank
def forced():
    return {f'force{i}':dict(mode='eos',horizon=32,budget=1.,force=i) for i in range(8,31)}
plan=dict(phase=phase,arms=forced() if timebank else probes(),seeds=[404]) if pilot else read(Path(phase+'.json'))
assert phase==plan['phase'] and (pilot or plan['seeds']==([101,202,707] if extend_ca else [505,606]))
arms=plan['arms']
if extend_ca:
    from .adaptive_ca_extend import locked
    assert plan==locked()
elif not pilot:assert arms==read(root/(phase+'_dev')/'config.json')['plan']['arms']
full=all(a['mode']=='eos' for a in arms.values())
assert full or not any(a['mode']=='eos' for a in arms.values())
p=root/phase
p.mkdir(exist_ok=True)
for folder in ('direct404','cells'):(p/folder).mkdir(exist_ok=True)
ver=hashlib.sha256(b''.join((mod/f).read_bytes() for f in ['adaptive_gpu.py','adaptive.py','adaptive_eos.py','adaptive_records.py','adaptive_spread.py','adaptive_compact.py','adaptive_opt.py','adaptive_opt_coverage.py','adaptive_opt_ca.py','../rollout.py'])+Path('src/llada_sampler.py').read_bytes()).hexdigest()
if any('loss_signal' in s for s in arms.values()):
    ver=hashlib.sha256(ver.encode()+(mod/'adaptive_opt_risk.py').read_bytes()).hexdigest()
if extend_ca:
    ver=hashlib.sha256(ver.encode()+(mod/'adaptive_ca_extend.py').read_bytes()).hexdigest()
def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False))
    os.replace(tmp,path)
def snap(state,**extras):
    info=dict(state=state,phase=phase,matched404=len(list((p/'direct404').glob('*.json'))),
              n=len(list((p/('direct404' if pilot else 'cells')).glob('*.json'))),total=(30 if pilot else 90 if extend_ca else 60)*len(arms),**extras)
    save(p/'progress.json',info)
    with tarfile.open(p/'snapshot.tmp','w:gz',compresslevel=1) as tf:
        for f in [*p.glob('*.json'),p/'direct404',p/'cells']:tf.add(f)
        if extend_ca and (root/'v2fill707').exists():tf.add(root/'v2fill707')
    os.replace(p/'snapshot.tmp',p/'snapshot.tar.gz')
    print(info,flush=True)
def reference(s,j):
    if s in (101,202):return read(Path('cells')/f'{s}_{j:02}_det.json')
    folder=Path('round2') if s in [404,505] else root/'fresh'
    return read(folder/'cells'/f'{s}_{j:02}_det.json')
def same(a,b):
    return all(a[k]==b[k] for k in ['id','seed','item_seed','nfe','gold_count','revision','ids','order','groups','texts'])

@torch.inference_mode()
def batch(model,tok,proto,role,item,s,j,names,fast):
    start=time.monotonic()
    offset=int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4],'big')%100000
    seed=42+(s-42)*10000000+100*offset
    dev=model.device
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    gen=torch.Generator(device=dev).manual_seed(seed ^ 0x6A09E667)
    n=8*len(names)
    prompt=b.format_prompt(item,proto,mode='unified_fewshot',tokenizer=tok)
    enc=tok([prompt]*n,return_tensors='pt',padding=True)
    assert enc['attention_mask'].all()
    x=torch.cat([enc['input_ids'].to(dev),torch.full((n,64),126336,device=dev,dtype=torch.long)],1)
    order=torch.zeros_like(x[:,-64:])
    row=torch.arange(n,device=dev)
    def init(a):
        if a=='det':return None
        if timebank:return arms[a]['force']
        if arms[a].get('edc'):return Coverage([arms[a]])
        if arms[a].get('optimized'):return Policy([arms[a]])
        if arms[a].get('spread'):return Spread(arms[a])
        if arms[a].get('ladder'):return Records(arms[a])
        return Crossing(arms[a]) if full else Evidence([arms[a]])
    st=[init(a) for a in names]
    measurements=[];lexical=[]
    stop_ids=torch.tensor(list(role.stop_ids),device=dev)
    trace=np.zeros((len(names),32,8,3))
    fired=np.full((len(names),8),-1)
    old=None
    for t in range(32):
        gx=x[:,-64:];mask=gx==126336
        out=model(x,attention_mask=None,use_cache=False)
        logits=out.logits[:,-64:,:].float()
        del out
        logits[:,:,126336]=-torch.inf
        logits.div_(.6)
        m=logits.softmax(-1).max(-1).values
        rank=m.masked_fill(~mask,-torch.inf)
        idx=torch.stack([v.topk(2).indices for v in rank])
        if full or t<8:
            # All rules require position 0 still masked. No earlier stop exists.
            now=b.llada._top_p_logits(logits[:,0],.95).softmax(-1)
            if t==0:old=now
            vals,ix=(now*role.lex_mask.float()).topk(32,dim=-1)
            mass=torch.minimum(vals,old.gather(1,ix))[:,1:].double().sum(1)
            tv=(.5*(now-old).abs().sum(1)).double()
            old=now
            valid=mask[:,0]&~(idx==0).any(1)
            if full:valid&=(mask|torch.isin(gx,stop_ids)).all(1)
            meta=torch.stack([valid.double(),tv,mass,m[:,0].double()]).cpu().numpy()
            u=torch.rand((8,1),device=dev,dtype=torch.double,generator=gen)[:,0].cpu().numpy()
            if full and names[0]=='det':
                measurements.append(np.vstack([u,meta[:,:8]]).T.tolist())
                if timebank:
                    lexical.append(torch.stack((ix[:8].double(),vals[:8].double()),2).cpu().tolist())
            for h,state in enumerate(st):
                if state is None:continue
                v,d,a,c=meta[:,h*8:(h+1)*8]
                live=fired[h]<0
                if timebank:
                    z=((t==state)*v*live)[None,:]
                    cdf=trace[h,t-1,:,2][None,:]+z
                elif isinstance(state,(Policy,Coverage)):
                    sl=slice(8*h,8*h+8)
                    features=torch.stack((ix[sl].double(),vals[sl].double()),2).cpu().numpy()
                    z,cdf=state.step(t,v*live,np.zeros(8),d,a,c,lex=features)
                else:z,cdf=state.step(t,v*live,np.zeros(8),d,a,c)
                fire=(u<z[0])&live
                fired[h,fire]=t
                trace[h,t]=np.stack([z[0],fire,cdf[0]],1)
            idx[:,1]=torch.where(torch.as_tensor(fired.reshape(-1)==t,device=dev),0,idx[:,1])
        else:
            trace[:,t,:,2]=trace[:,7,:,2]
        assert ((idx[:,0]!=idx[:,1])&mask.gather(1,idx).all(1)).all()
        probs=b.llada._top_p_logits(logits[row[:,None],idx],.95).softmax(-1)
        V=logits.shape[-1]
        if fast:
            # Same full (8,64,V) exponential race as torch.multinomial(1).
            # Dereference only the two committed positions of each row.
            noise=torch.empty((8*64,V),device=dev,dtype=probs.dtype).exponential_().reshape(8,64,V)
            draw=((probs/probs.sum(-1,keepdim=True))/noise[(row%8)[:,None],idx]).argmax(-1)
            del noise
        else:
            # Exact unmodified PyTorch sampler, restoring the token RNG per arm.
            state_rng=torch.cuda.get_rng_state()
            draws=[]
            for i in range(0,n,8):
                sl=slice(i,i+8);uix=torch.arange(8,device=dev)[:,None]
                dense=torch.zeros_like(logits[sl]);dense[:,:,0]=1
                dense[uix,idx[sl]]=probs[sl]
                torch.cuda.set_rng_state(state_rng)
                draws.append(torch.distributions.Categorical(probs=dense).sample().gather(1,idx[sl]))
                del dense
            draw=torch.cat(draws)
        gx.scatter_(1,idx,draw)
        order.scatter_(1,idx,t+1)
        del logits,probs
    assert not (gx==126336).any()
    ans={}
    for h,name in enumerate(names):
        sl=slice(h*8,h*8+8)
        ids=gx[sl].tolist()
        texts=[b.strip_generation_text(b.llada.decode_ids_clipped_at_stop(tok,u,tuple(role.stop_ids),skip_special_tokens=True),'coverageqa') for u in ids]
        groups=[b.match_coverageqa_group(v,item['answers'],item.get('category')) for v in texts]
        record=dict(id=item['id'],seed=s,item_seed=seed,revision=b.REV,gold_count=len(item['answers']),arm=name,nfe=32,
            ids=ids,texts=texts,groups=groups,order=order[sl].tolist(),ver=ver,spec=arms.get(name),fast=fast)
        if full and name=='det':record['measurements']=measurements
        if timebank and name=='det':record['lexical']=lexical
        if name!='det':
            assert trace[h,:,:,1].sum(0).max()<=1 and trace[h,:,:,2].max()<=arms[name]['budget']+1e-10
            record.update(fused_trace=trace[h].tolist(),replay=dict(times=fired[h].tolist(),budget_used=trace[h,-1,:,2].tolist(),solver_gap=0.))
            if 'loss_signal' in arms[name]:
                ledger=st[h].loss
                record['loss_budget']=dict(spent=ledger.spent[0].tolist(),limited=ledger.tight[0].tolist())
        ans[name]=record
    return ans,time.monotonic()-start

def verify(rows,s,j):
    det=reference(s,j)
    assert same(rows['det'],det),('det',s,j)
    if pilot:bank=read(root/'bank404/records'/f'{j:02}.json')
    for name,r in rows.items():
        if name=='det':continue
        for k in ['ids','groups','order','texts']:
            assert all(r[k][i]==det[k][i] for i,t in enumerate(r['replay']['times']) if t<0),(s,j,name,k)
            if pilot:
                assert all(r[k][i]==bank['branches'][str(t)][k][i] for i,t in enumerate(r['replay']['times']) if 0<=t<8),(s,j,name,k)
        if s==404 and not pilot:
            saved=read(root/(phase+'_dev')/'cells'/f'404_{j:02}_{name}.json')
            assert same(r,saved) and r['replay']['times']==saved['replay']['times'],(s,j,name)
def main():
    assert 'A100' in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(1)
    cfg=dict(plan=plan,ver=ver,device=torch.cuda.get_device_name(),torch=torch.__version__,model=b.REV)
    if (p/'config.json').exists():assert read(p/'config.json')==cfg
    save(p/'config.json',cfg)
    snap('LOADING')
    proto=b.load_protocol('configs/r6_protocol.yaml')
    ids=set(read(Path('configs/split_manifest.json'))['splits']['coverageqa']['dev_touched'])
    items=b.load_frozen_dataset('coverageqa',allowed_ids=ids)
    assert len(items)==len(ids)==30
    spec=proto['models']['llada_instruct']
    model,tok=b.load_model_and_tokenizer(spec['id'],proto,True,precision='bf16',revision=b.REV)
    role=b.build_role_lookup_table(tok,model.config.vocab_size,spec['stop_token_ids'],mask_token_id=spec['mask_token_id'],device=model.device)
    mode=0
    controls=read(p/'controls.json') if (p/'controls.json').exists() else {}
    names=['det',*arms]
    for s in ([404] if pilot else plan['seeds'] if extend_ca else [404,505,606]):
        if s!=404 and not extend_ca:assert len(list((p/'direct404').glob('*.json')))==30*len(arms)
        for j,item in enumerate(items):
            if extend_ca and s==707:
                from .adaptive_ca_extend import complete_partner
                complete_partner(model,tok,proto,role,j,item)
            folder=p/('direct404' if s==404 else 'cells')
            key=f'{s}_{j:02}'
            if key in controls and all((folder/f'{key}_{a}.json').exists() for a in arms):
                mode=max(mode,controls[key]['mode']);continue
            while True:
                try:
                    if mode<2:
                        rows,seconds=batch(model,tok,proto,role,item,s,j,names,mode==0)
                    else:
                        rows={};seconds=0.
                        for name in names:
                            part,dt=batch(model,tok,proto,role,item,s,j,[name],False)
                            rows.update(part);seconds+=dt
                    verify(rows,s,j)
                    break
                except (AssertionError,torch.cuda.OutOfMemoryError) as err:
                    print('RECHECK',s,j,mode,str(err)[:200],flush=True)
                    if mode==2:raise
                    mode+=1
                    torch.cuda.empty_cache()
            controls[key]=dict(mode=mode,seconds=seconds,match=True,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            for a in arms:save(folder/f'{key}_{a}.json',rows[a])
            if pilot:
                save(p/f'stats_{j:02}.json',dict(id=item['id'],series=rows['det']['measurements'],lexical=rows['det'].get('lexical')))
            save(p/'controls.json',controls)
            snap('VALIDATING' if s==404 else 'RUNNING',seed=s,prompt=j,seconds=round(seconds,2),mode=mode)
    assert len(controls)==(30 if pilot else 90)
    snap('DONE')
if __name__=='__main__':
    try:main()
    except BaseException:
        snap('FAILED',error=traceback.format_exc()[-1200:])
        raise

"""New interventions over the exact B200 baseline bundle."""
import re,time
from collections import Counter
from unittest.mock import patch
import torch
from src.data_utils import format_prompt,strip_generation_text
from src.llada_sampler import _top_p_logits
from src.metrics.knowledge import match_coverageqa_group
from src.official_baselines import adapters
from experiments.reach_dev.pool.confirm import arms as confirm
from experiments.reach_dev.pool.lfcode import b200_arms as core, opening,openfirst,run_first,run_night,run_open
from experiments.reach_dev.pool.m3lf import policy,run
from experiments.reach_dev.pool.position import arms as pos
from experiments.reach_dev.pool.qampari.plan import ASK
from experiments.reach_dev.pool.qampari.questions import plain
from . import plan,timing

def encode(kit,text):
    return kit.tok(text,add_special_tokens=False)['input_ids']

def prompt(kit,item):
    return encode(kit,format_prompt(item,kit.proto,mode=kit.mode,tokenizer=kit.tok))

def prepare(kit,raw,seed,level):
    extra={}
    if level in ('F','C','T'): return raw,extra
    i=raw['id']
    r=dict(raw,dataset='coverageqa',question=raw['question'].strip()+' '+ASK)
    if level in ('Q','P-Q'):
        extra['domain']=r['domain']
    else:
        b=pos.place(pos.parting(kit.tok,r['answers']))
        if level=='R':
            assert 2<=b<16,(i,b)
            j=b
        else:
            col='L' if kit.name=='llada' else 'D'
            j=int(r['j_'+col])
            if b!=int(r[col]): raise ValueError(f'tokenizer mismatch {kit.name} {i}: {b} vs {r[col]}')
        prefixes=Counter(tuple(encode(kit,g[0])[:b-1]) for g in r['answers'])
        extra.update(b=b,j=j,pair=r.get('pair'),prefix=list(prefixes.most_common(1)[0][0]))
    if level=='E':
        docs=sorted(r['evidence'],key=lambda d:plan.hashkey(f"{i}|{seed}|{d['pid']}"))
        # Bound memory for five proofs, preserving an equal allowance for each.
        passages=[encode(kit,d['text']) for d in docs]
        r['question']='\n'.join(kit.tok.decode(t[:96]) for t in passages)+'\n\n'+r['question']
        extra.update(proof_ids=[d['pid'] for d in docs],proof_groups=[d['group'] for d in docs],
                     proof_lengths=[len(t) for t in passages],proof_cap=96,prompt_length=len(prompt(kit,r)))
    return r,extra

class Adaptive(core.Hot):
    """The earliest nontrivial nucleus on each draft. No reference information."""
    def tokens(self,original):
        def f(logits,**kw):
            out=original(logits,**kw)
            self.n=logits.shape[1]
            x0=out['x0'].clone()
            for k,row in enumerate(self.seen['x'][:,-self.n:].tolist()):
                if self.log[k] or opening.MASK not in row: continue
                j=row.index(opening.MASK)
                if j>=6 or any(v in opening.STOPS for v in row[:j]): continue
                q=out['sample_probs'][k,j]
                count=(q>0).sum()-(q[list(opening.STOPS)]>0).sum()
                if int(count)<2: continue
                v,w,offered=self.law(q,out['raw_probs'][k,j],row[:j])
                u=torch.rand(1,generator=self.g,device=w.device,dtype=w.dtype)*w.sum()
                a=int(torch.searchsorted(w.cumsum(0),u,right=True).clamp_max(len(v)-1))
                x0[k,j]=v[a]
                self.log[k].append((j,int(v[a]),offered,round(float(w[a]),5)))
            out['x0']=x0
            for key in ('raw','sample','rank'):
                out['chosen_'+key+'_probs']=out[key+'_probs'].gather(-1,x0[...,None])[...,0]
            return out
        return f

def adaptive(kit,item,seed,arm,data):
    s=Adaptive(kit.seen,confirm.codes(kit,item,seed),None)
    with patch.object(policy,'lfstart2',lambda:s):
        row=run_open.plain(kit.model,kit.tok,kit.proto,kit.table,kit.seen,item,seed,'lfstart2',data,kit.mode)
    assert all(not l or row['ids'][k][l[0][0]]==l[0][1] for k,l in enumerate(s.log))
    return dict(row,opening=s.log,predicted=[l[0][0]+1 if l else None for l in s.log])

def factorial(kit,item,seed,arm):
    where,beta=arm.split('_beta')
    class Table(pos.Place):
        def pick(self,z): return 0 if where=='first' else super().pick(z)
    t=Table(kit.model,kit.tok,item['question'],prompt(kit,item),64,power=float(beta))
    # Reserve the maximal 9 steps for all four arms, even when no check is triggered.
    assert t.rows<=pos.MOST_ROWS and t.at<46
    with patch.object(adapters,'generate_egi_paper_batch',pos.started(t)),patch.dict(run.SIZE,{'covtest':(46,23)}):
        row=run_first.generate(kit.model,kit.tok,kit.proto,kit.table,kit.seen,item,seed,'egi_paper','covtest',kit.mode)
    assert all(o[t.at]==1 and o.count(1)==1 for o in row['order'])
    assert not t.tokens or all(x[t.at] in (*t.tokens,*run.STOPS) for x in row['ids'])
    return dict(row,place=t.at+1,kind=t.kind,look_rows=t.rows,beta=float(beta),
                options=dict(tokens=t.tokens,p=t.p,odds=t.odds,w=t.w.tolist() if t.tokens else []))

class ListTable(openfirst.Table):
    def run(self,rows):
        first=self.rows==0
        z=super().run(rows)
        if first:
            y=z[0,len(self.prompt)].float().clone()
            y[opening.MASK]=-torch.inf
            self.stop_probs=_top_p_logits(y/.6,.95).softmax(-1)
        return z

def list_only(kit,item,seed):
    t=ListTable(kit.model,kit.tok,item['question'],prompt(kit,item),64)
    if t.kind!='closed':
        # Reuse the table just paid for. No second lookup.
        with patch.object(openfirst,'Table',return_value=t):
            row=run_first.generate(kit.model,kit.tok,kit.proto,kit.table,kit.seen,item,seed,'openfirst','covtest',kit.mode)
        return dict(row,fallback=True)
    g=torch.Generator().manual_seed(int(plan.hashkey(f"{item['id']}|{seed}|list")[:14],16))
    stop=t.stop_probs[list(opening.STOPS)].cpu().double()
    weights=torch.cat([t.w.cpu()*(1-stop.sum()).clamp_min(0),stop])
    chosen=torch.multinomial(weights,8,replacement=True,generator=g).tolist()
    options=t.answers+[[v] for v in opening.STOPS]
    ids=[options[k] for k in chosen]
    texts=[strip_generation_text(kit.tok.decode(a),'coverageqa') if a and a[0] not in opening.STOPS else '' for a in ids]
    return dict(texts=texts,ids=ids,kind=t.kind,look_rows=t.rows,fallback=False,chosen=chosen,stop_mass=float(stop.sum()))

def relaxed(text,groups):
    x=plain(text)
    if not x: return None
    which={i for i,g in enumerate(groups) for n in g if x in (plain(n),plain(re.sub(r'\s*\([^()]*\)\s*$','',n)))}
    return next(iter(which)) if len(which)==1 else None

def score(row,item,level):
    groups=item['answers']
    if level in ('F','C'):
        row['groups']=[match_coverageqa_group(x,groups,item.get('category')) if x else None for x in row['texts']]
    else:
        lookup={plain(n):k for k,g in enumerate(groups) for n in g if plain(n)}
        row['groups']=[lookup.get(plain(x or '')) for x in row['texts']]
        if level in ('Q','P-Q'):
            row['relaxed']=[a if a is not None else relaxed(x or '',groups) for a,x in zip(row['groups'],row['texts'])]
    assert len(row['groups'])==(16 if row['arm'].endswith('_16') else 8)

@torch.inference_mode()
def generate(kit,raw,seed,arm,level):
    item,extra=prepare(kit,raw,seed,level)
    # Only text, not references, enters a generation method. Score after timing.
    req={k:item[k] for k in ('question','dataset','id','split')}
    cost=dict(calls=0,sequences=0,tokens=0)
    def track(_,args,kw):
        x=args[0] if args else kw['input_ids']
        cost['calls']+=1
        cost['sequences']+=len(x)
        cost['tokens']+=x.numel()
    hook=kit.model.register_forward_pre_hook(track,with_kwargs=True)
    def sync():
        if kit.model.device.type=='cuda': torch.cuda.synchronize()
    try:
        sync()
        start=time.monotonic()
        if level=='T': row=timing.grid(kit,item,seed)
        elif level=='F': row=factorial(kit,req,seed,arm)
        elif arm=='listonly': row=list_only(kit,req,seed)
        else:
            actual=arm.removesuffix('_16')
            if arm.startswith('hot_'):
                target=1 if arm=='hot_first' else extra['j']+int(arm.endswith('_plus_1'))
                actual='hot'+str(target-1)
                extra['target']=target
            def call(s): return core.generate(kit,req,s,actual,'covtest')
            row=call(seed)
            if arm.endswith('_16'):
                second=call(seed+10000)
                row={k:row[k]+second[k] for k in ('ids','texts')}
                row['batch_seeds']=[seed,seed+10000]
        sync()
        elapsed=time.monotonic()-start
    finally: hook.remove()
    row.update(id=item['id'],model=kit.name,arm=arm,data=level,seed=seed,seconds=elapsed,cost=cost,
               gold_count=len(item['answers']),split=item['split'],**extra)
    if level!='T': score(row,item,level)
    if 'b' in extra:
        row['prefix_hits']=[len(extra['prefix'])==extra['b']-1 and x[:extra['b']-1]==extra['prefix'] for x in row['ids']]
    return row

def install():
    confirm.install()
    core.HOT.update({f'hot{i}':i for i in range(16)})
    core.HOT['first_nontrivial']=None
    previous=core.controlled
    core.controlled=lambda kit,item,seed,arm,data: (adaptive if arm=='first_nontrivial' else previous)(kit,item,seed,arm,data)

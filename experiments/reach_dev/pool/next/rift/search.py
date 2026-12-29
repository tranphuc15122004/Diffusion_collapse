"""Right-context interventions on one dLLM canvas. No answer, category, or label input."""
import math
from types import SimpleNamespace
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.lfcode import opening as O
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, method as M
from .plan import hashed


def masked(net,prompt,canvases):
    # Net wraps Dream's one-place shift. Never retain full prompt logits.
    x = net([prompt+row for row in canvases])[:,len(prompt):len(prompt)+B.SHOWN].float().clone()
    x[...,O.MASK] = -torch.inf
    return x


def pivot(top):
    # Keep up to two shared initial tokens, if a strict majority agrees.
    pre=[]
    for d in range(2):
        if len(top)<2 or d>=len(top[0]['ids']): break
        trial=pre+[top[0]['ids'][d]]
        if sum(list(a['ids'][:d+1])==trial and len(a['ids'])>d+1 for a in top)*2<=len(top): break
        pre=trial
    return pre


def probe(net,prompt,top,arm,i):
    pre=pivot(top)
    d=len(pre)
    seen={a['ids'][d] for a in top if len(a['ids'])>d and list(a['ids'][:d])==pre}
    blank=pre+[O.MASK]*(B.CELLS-d)
    # Same length and prefix for untreated and treated probes. One + twelve rows.
    raw=masked(net,prompt,[blank])[0]
    pos=list(range(d+1,d+4))
    ordinary=raw[pos].clone()
    ordinary[:,list(O.STOPS)]=-torch.inf
    anchors=ordinary.topk(4,-1).indices.tolist()
    canvases=[]
    for j,tokens in zip(pos,anchors):
        for t in tokens:
            row=blank.copy();row[j]=t;canvases.append(row)
    cond=masked(net,prompt,canvases)[:,d].reshape(3,4,-1)
    p0=raw[d].softmax(-1)
    p=cond.softmax(-1)
    logp=p.clamp_min(1e-30).log()
    kl=(p*(logp-p0.clamp_min(1e-30).log())).sum(-1).mean(1)
    ig=-(p0*p0.clamp_min(1e-30).log()).sum()+(p*logp).sum(-1).mean(1)
    s=raw[pos].softmax(-1)
    entropy=-(s*s.clamp_min(1e-30).log()).sum(-1)
    # Independent one-draw-per-anchor occupancy proxy on unseen gap tokens.
    gain=(1-(1-p).prod(1))
    gain[:,list(set(O.STOPS)|{O.MASK})]=0
    unfiltered=gain.sum(-1).tolist()
    if seen: gain[:,list(seen)]=0
    scores=dict(unfiltered=unfiltered,recover=gain.sum(-1).tolist(),kl=kl.tolist(),ig=ig.tolist(),entropy=entropy.tolist())
    rule=arm if arm in scores else 'recover'
    idx=int(hashed(i+'|anchor')[:12],16)%3 if arm=='random' else max(range(3),key=lambda k:scores[rule][k])
    j=pos[idx]
    # The matched deletion uses the same selected anchors but hides them when reading the gap.
    gap=(p0.expand(4,-1) if arm in ('left','delete') else p[idx]).clone()
    gap[:,list(O.STOPS)]=-1
    w,tok=gap.topk(2,dim=-1)
    w=w.tolist();tok=tok.tolist()
    anchor_mass=s[idx,anchors[idx]].tolist()
    starts=[]; mass=[]
    for k,a in enumerate(anchors[idx]):
        for l,t in enumerate(tok[k]):
            row=blank.copy();row[j]=a;row[d]=t
            starts.append(row)
            mass.append(max(anchor_mass[k],1e-30)*max(w[k][l],1e-30))
    # Fill remaining inner gaps, then resolve the suffix with both sides of the gap in view.
    z=masked(net,prompt,starts)
    if j>d+1: z[:,d+1:j,list(O.STOPS)]=-torch.inf
    # Any already-fixed token must be scored before exposing it, never on its own visible logit.
    fixed=z[:,j+1].softmax(-1).amax(-1).tolist() if j==d+1 else []
    fill=z.argmax(-1).tolist()
    if j>d+1:
        inner=z[:,d+1:j].softmax(-1).amax(-1).prod(-1).tolist()
        mass=[m*max(v,1e-30) for m,v in zip(mass,inner)]
    for r,row in enumerate(starts):
        for b in range(d+1,j): row[b]=fill[r][b]
        if j==d+1: row[j+1]=fill[r][j+1]
    del z
    y=masked(net,prompt,starts)
    probs,ids=y.softmax(-1).max(-1)
    ext=[]
    for n,(start,v,weights,m) in enumerate(zip(starts,ids.tolist(),probs.tolist(),mass)):
        ans=start[:j+1]
        for k in range(j+1,B.SHOWN):
            m*=max(weights[k] if start[k]==O.MASK else fixed[n],1e-20)
            token=v[k] if start[k]==O.MASK else start[k]
            if token in O.STOPS:
                text=net.tok.decode(ans).strip().rstrip('.')
                if B.key(text):
                    ext.append(dict(text=text,ids=ans,p=max(m,1e-35),at=[d+1,j+1]))
                break
            ans.append(token)
    return ext,dict(gap=d+1,anchor=j+1,probes=anchors,choice=idx,seen=sorted(seen),
                    left_top=tok,score=scores,extra=[a['text'] for a in ext])


def mixture(base,extra):
    """Normalized route weights are proposal scores, never joint model likelihoods."""
    out={}
    for group,weight in ((base,.75),(extra,.25)):
        total=sum(x['p'] for x in group)
        for a in group:
            k=B.key(a['text'])
            if k not in out: out[k]=dict(a,p=0.)
            out[k]['p']+=weight*a['p']/max(1e-40,total)
    return sorted(out.values(),key=lambda x:-x['p'])[:24]


def constrained(q,s):
    """Maximize proxy expected distinct successes subject to a proxy accuracy floor."""
    r=[1/(1+math.exp(-max(-12.,min(12.,v)))) for v in s]
    acc=lambda w:sum(a*b for a,b in zip(w,r))
    div=lambda w:sum(b*(1-(1-a)**8) for a,b in zip(w,r))
    floor=acc(q)
    lo,hi=0.,1.
    best=B.share(r,8,0.)
    if acc(best)<floor:
        for _ in range(18):
            best=B.share(r,8,hi)
            if acc(best)>=floor: break
            hi*=2
        for _ in range(24):
            mid=(lo+hi)/2
            w=B.share(r,8,mid)
            if acc(w)>=floor: hi=mid;best=w
            else: lo=mid
    if acc(best)+1e-9<floor or div(best)+1e-9<div(q): best=q
    return best,dict(acc_floor=floor,acc_proxy=acc(best),div_before=div(q),div_after=div(best))


def rank(net,prompt,text,pool,arm):
    ask=B.Ask(net,net.tok,text)
    one=ask.checks(['conditions~'],[x['text'] for x in pool])['conditions~']
    clip=lambda x:max(-B.CAP,min(B.CAP,x))
    rank0=[math.log(max(x['p'],1e-35))/4+2.5*clip(v) for x,v in zip(pool,one)]
    idx=sorted(range(len(pool)),key=lambda k:-rank0[k])[:16]
    keep=[pool[k] for k in idx]
    marks=ask.side([x['text'] for x in keep],4)
    check=B.verdict({'conditions~':[one[k] for k in idx]},marks,'conditions~+list:4')
    s=list(check); rec=[]
    if arm in ('mask','rift','delete','prefix77'):
        # One masked branching token per survivor. One-token answers are neutral.
        todo=[]; loc=[]
        for k,a in enumerate(keep):
            ids=list(a['ids'])
            if len(ids)<2: continue
            h=next((j-1 for j in a['at'] if 1<=j<=len(ids)),0)
            row=ids+[O.STOPS[-1]]+[O.MASK]*(B.CELLS-len(ids)-1)
            row[h]=O.MASK
            todo.append(row);loc.append((k,h,ids[h]))
        if todo:
            z=masked(net,prompt,todo)
            z=z[range(len(todo)),[h for _,h,_ in loc]].log_softmax(-1)
            values=z[range(len(todo)),[t for _,_,t in loc]].tolist()
            for (k,h,_),v in zip(loc,values):
                rec.append([k,h+1,v])
                s[k]+=.25*max(-B.CAP,v)
    q=B.formula([max(a['p'],1e-35) for a in keep],s)
    audit={}
    if arm in ('rift','delete','prefix77'): q,audit=constrained(q,s)
    table=SimpleNamespace(w=torch.tensor(q,dtype=torch.float64),answers=[a['ids'] for a in keep],
                          kind='tree',calls=net.calls,rows=net.rows)
    return table,dict(kept=[a['text'] for a in keep],condition=one,verification=check,
                      reconstruction=rec,q=q,**audit)


def make(kit,item,data,arm):
    prompt=kit.tok(format_prompt(item,kit.proto,mode=kit.mode,tokenizer=kit.tok),add_special_tokens=False)['input_ids']
    text=item.get('question') or item['query']
    short,root,known,before,extra=M.begin(kit,text,prompt,run.SIZE[data][0])
    if not short: return None,dict(route='open',rows=before)
    net=B.Net(kit.model);net.tok=kit.tok
    prefix=arm in ('prefix96','prefix77')
    limit={'prefix96':96,'prefix77':77}.get(arm,48)
    tree=B.grow(net,prompt,root,limit,known,kit.tok,(24,))[0]
    base=B.merge(tree,kit.tok,most=24 if prefix else 16)
    detail=dict(prefix=[x['text'] for x in base])
    if prefix:
        pool=base
    else:
        ext,obs=probe(net,prompt,base,arm,item['id'])
        pool=mixture(base,ext);detail.update(obs)
    detail.update(pool=[x['text'] for x in pool],search_rows=net.rows)
    if len(pool)<2:
        return None,dict(detail,route='sparse',rows=before+net.rows)
    table,notes=rank(net,prompt,text,pool,arm)
    return table,dict(detail,**notes,route='tree',rows=before+net.rows,calls_after_gate=net.calls)

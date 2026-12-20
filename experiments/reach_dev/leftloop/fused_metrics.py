"""Vectorized matched-prompt metrics. Only used after a policy is fixed."""
import numpy as np
from math import comb
from collections import Counter
draws=np.random.default_rng(42).integers(30,size=(5000,30))
boot=np.stack([np.bincount(row,minlength=30) for row in draws],axis=1).astype(np.float32)
arr=np.zeros((9,9,9))
for h in range(9):
    for m in range(h+1):
        for c in range(h+1):arr[h,m,c]=1-comb(h-c,m)/comb(h,m)
def hits(g):return int((g>=0).sum())
def groups(g):return len(set(g.tolist())-{-1})
def metrics(g,ref,lead):
    # Exact rarefaction for each possible count of each distinct class.
    out=np.zeros((*g.shape[:-1],4))
    nh=(g>=0).sum(-1)
    out[...,0]=nh
    refs=[ref,lead]
    for j,r in enumerate(refs):
        h=hits(r)
        m=np.minimum(nh,h)
        counts=Counter(x for x in r if x>=0)
        for c in counts.values():out[...,2+j]-=arr[h,m,c]
    for i in range(8):
        v=g[...,i]
        if i:unique=(v>=0)&(g[...,:i]!=v[...,None]).all(-1)
        else:unique=v>=0
        count=(g[...,i:]==v[...,None]).sum(-1)
        out[...,1]+=unique
        for j,r in enumerate(refs):out[...,2+j]+=unique*arr[nh,np.minimum(nh,hits(r)),count]
    return out
def lower(x,scale):
    uniq,rev=np.unique(x,axis=0,return_inverse=True)
    lo=np.empty(len(uniq))
    for start in range(0,len(uniq),512):
        y=uniq[start:start+512].astype(np.float32)@boot
        lo[start:start+len(y)]=np.quantile(y.astype(np.float64),.025,axis=1)*scale
    return lo[rev.reshape(-1)]

def exact(w,branches,ref):
    """P(first intervention time) => conditional mean, integrating out position noise."""
    labs=np.unique(branches[branches>=0])
    if not len(labs):return np.zeros((len(w),3))
    out=[]
    for first in range(0,len(w),384):
        b=w[first:first+384]
        pg=np.einsum('nkj,gkj->ngj',b,(branches[None,:,:]==labs[:,None,None]).astype(float))
        h=pg.sum(1)
        assert h.max()<=1+1e-10
        miss=(1-h).clip(0,1)
        dp=np.zeros((len(b),len(labs),9,9))
        dp[:,:,0,0]=1.
        for j in range(8):
            nxt=dp*miss[:,None,j,None,None]
            nxt[:,:,1:,:]+=dp[:,:,:-1,:]*h[:,None,j,None,None]
            nxt[:,:,1:,1:]+=dp[:,:,:-1,:-1]*(h[:,None,j]-pg[:,:,j])[:,:,None,None]
            dp=nxt
        assert np.max(abs(dp[:,0,:,0].sum(1)-1))<1e-9
        delta=np.zeros(len(b))
        count=Counter(v for v in ref if v>=0)
        total=hits(ref)
        for k in range(1,9):
            m=min(k,total)
            if not m:continue
            ur=sum(arr[total,m,v] for v in count.values())
            delta+=dp[:,0,k,0]*(len(labs)-ur)-dp[:,:,k,m].sum(1)/comb(k,m)
        out.append(np.stack([h.sum(1),(1-np.prod(1-pg,axis=2)).sum(1),delta],axis=1))
    return np.concatenate(out)

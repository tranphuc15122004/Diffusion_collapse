# Exact joint over canvases; check log q_sigma(y) = a log P(y) + (a-1) sum_t H_a(X_t | y_<t), a=1/T, for any fixed order (no nucleus),
# then the effect of nucleus truncation on length under tail-first vs left-to-right.
import itertools, math, random
import numpy as np
rng=np.random.default_rng(0)
V=3; n=4
P=rng.dirichlet(np.ones(V**n)*.3).reshape((V,)*n)
def cond(P,fixed,i):
    idx=tuple(fixed.get(j,slice(None)) for j in range(P.ndim)); sub=P[idx]
    free=[j for j in range(P.ndim) if j not in fixed]; ax=tuple(k for k,j in enumerate(free) if j!=i)
    m=sub.sum(axis=ax); return m/m.sum()
def qlog(P,order,y,T):
    f={}; lq=0; H=0; a=1/T
    for i in order:
        p=cond(P,f,i); Z=(p**a).sum(); lq+=a*math.log(p[y[i]])-math.log(Z); H+=(math.log(Z)/(1-a) if a!=1 else 0); f[i]=y[i]
    return lq,a*math.log(P[y])+(a-1)*H
err=0; ent={}
for T in (.4,.6,1.):
  for order in itertools.permutations(range(n)):
    tot=0; q=[]
    for y in itertools.product(range(V),repeat=n):
        l,r=qlog(P,order,y,T); err=max(err,abs(l-r)); tot+=math.exp(l); q.append(math.exp(l))
    assert abs(tot-1)<1e-9
    q=np.array(q); ent.setdefault(T,[]).append(-(q*np.log(q)).sum())
print('max identity error',err); 
for T,e in ent.items(): print('T',T,'output entropy over orders min/max',round(min(e),4),round(max(e),4))

# Length model: length l in 1..L-1 , content positions l, EOS after. Heavy tail s(l). EOS decisions only.
def lens(L,tail,T=.6,topp=.95):
    base=np.array([.25,.2,.15]+[tail/(L-4)]*(L-4)); base[:3]*=(1-tail)/base[:3].sum(); s=base   # lengths 1..L-1
    a=1/T
    def samp(p):              # binary (event prob p) after rank-before-nucleus then temper
        hi=max(p,1-p)
        if hi>=topp: return 1. if p>.5 else 0.
        return p**a/(p**a+(1-p)**a)
    # tail-first: from right, at position i decide EOS given len<=i
    m=1.; tf=np.zeros(L-1); cum=s.cumsum()
    for l in range(L-1,1,-1):
        stop=samp(s[l-1]/cum[l-1]); tf[l-1]=m*stop; m*=1-stop
    tf[0]=m
    # left-to-right: at each position decide stop given len>=l
    m=1.; lr=np.zeros(L-1)
    for l in range(1,L):
        rem=s[l-1:].sum(); stop=samp(s[l-1]/rem) if rem>s[l-1] else 1.; lr[l-1]=m*stop; m*=1-stop
    H=lambda q:-(q[q>0]*np.log(q[q>0])).sum()
    return s[3:].sum(),tf[3:].sum(),lr[3:].sum(),H(s),H(tf),H(lr)
print('L  P(len>3): model, tail-first, L2R | entropy: model, tail-first, L2R')
for L in (8,16,32,64,128):
    print(L,*[round(x,3) for x in lens(L,.4)])
# concavity: mixture of orders
bad=0
for _ in range(20000):
    A,B=rng.dirichlet(np.ones(6)*.4,2); w=rng.random(); N=lambda p,K=8:(1-(1-p[:5])**K).sum(); M=w*A+(1-w)*B
    bad+= N(M)<w*N(A)+(1-w)*N(B)-1e-12
print('mixture below chord:',bad)

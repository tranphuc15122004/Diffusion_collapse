import torch,sys; sys.path.insert(0,'.')
from experiments.reach_dev.pool.m3plus.verdict import make_head,MASK
V=20;q=torch.zeros(3,4,V);q[:,:,2]=.64;q[:,:,3]=.36;q[1,0]=0;q[1,0,5]=1.
seen={'x':torch.full((3,9),7)}; seen['x'][:2,-4]=MASK; n=20000
def orig(l,**k): return {'x0':torch.full((3,4),2),'sample_probs':q,'raw_probs':q,'rank_probs':q}
g=torch.Generator().manual_seed(0); f=make_head(orig,seen,g,.5,lambda t:[{2:.25,3:.75,5:.1}[i] for i in t]); c=[f(torch.zeros(3,4,V))['x0'][:,0].tolist() for _ in range(4000)]
p=sum(x[0]==3 for x in c)/4000; print('P(3) %.3f expected %.3f'%(p,.6*.75/(.6*.75+.8*.25)), 'row1',{x[1] for x in c},'committed row untouched',{x[2] for x in c})

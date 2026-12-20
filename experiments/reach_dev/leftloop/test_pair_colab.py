"""Numerical and exhaustive finite checks on Colab, independent of generation."""
from pathlib import Path
import ast,json,torch
import numpy as np
from itertools import product
def checks():
    path=Path('/content/lf19_pair.py')
    src=ast.parse(path.read_text())
    fn=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='choose_probability')
    scope={'torch':torch}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),scope)
    choose=scope['choose_probability']
    torch.manual_seed(490)
    n=240
    h=torch.rand(n,31,dtype=torch.double).pow(3)
    h/=h.sum(1,keepdim=True)
    h*=torch.rand(n,1,dtype=torch.double)
    c=torch.rand(n,1,dtype=torch.double)*.6
    cap=torch.rand(n,1,dtype=torch.double)*.95
    cap[:4]=0.;h[4:8]=0.;c[8:12]=0.
    lam=.7
    z,err=choose(h,c,cap,lam)
    def val(t):return (1-(1-t*h.unsqueeze(1)).pow(8)).sum(2,keepdim=True)/8-c[:,None]*t-.5*lam*t*t
    grid=cap[:,None]*torch.linspace(0,1,2001,dtype=torch.double)[None,:,None]
    regret=(val(grid).max(1).values-val(z[:,None]).squeeze(1)).max().item()
    assert regret<1e-11 and err.max()<1e-6 and (z<=cap).all() and (z>=0).all()
    # Exact distribution of counts for two alternate marks and a null result.
    weights=np.asarray([.17,.09,.74])
    exact=sum(len(set(a)-{2})*np.prod(weights[list(a)]) for a in product(range(3),repeat=8))
    formula=np.sum(1-(1-weights[:2])**8)
    assert abs(formula-exact)<1e-11
    # Test dependence inequality for every 2x2 joint table with total count 25.
    gap=0.;count=0
    for i in range(26):
        for j in range(26-i):
            for k in range(26-i-j):
                a=np.array([[i,j],[k,25-i-j-k]])/25
                x,y=a.sum(0),a.sum(1)
                gap=max(gap,np.abs(a-np.outer(y,x)).sum()/2-min(1-x@x,1-y@y))
                count+=1
    assert gap<1e-12
    rng=np.random.default_rng(7)
    budget=rng.uniform(.001,.99,size=10000)
    survival=np.ones_like(budget)
    for step in range(32):
        z=np.minimum(rng.uniform(0,.1,len(budget)),np.maximum(0,1-(1-budget)/survival))
        survival*=1-z
    violation=np.max(1-survival-budget)
    assert violation<1e-12
    # Enumerate TV between path laws of a three-step binary process.
    # Token probability and hazard vary with the number of preceding ones.
    laws=[]
    for intervention in [False,True]:
        law={((),()):1.}
        for t in range(3):
            updated={}
            for (actions,tokens),mass in law.items():
                hazard=0. if not intervention or any(actions) else .12+.05*sum(tokens)
                for a in [0,1]:
                    prob=.25+.1*sum(tokens)+.2*a
                    for b in [0,1]:
                        updated[actions+(a,),tokens+(b,)]=mass*(hazard if a else 1-hazard)*(prob if b else 1-prob)
            law=updated
        laws.append(law)
    tv=sum(abs(v-laws[0][k]) for k,v in laws[1].items())/2
    departure=sum(v for (actions,_),v in laws[1].items() if any(actions))
    assert abs(tv-departure)<1e-12
    result={'solver_cases':n,'grid_size':2001,'max_grid_regret':regret,'max_dual_gap':err.max().item(),
        'expected_alt_exact':exact,'formula_error':abs(formula-exact),'joint_tables':count,'max_dependence_violation':float(gap),
        'budget_paths':len(budget),'max_budget_violation':float(violation),'path_TV':tv,'departure':departure}
    Path('/content/lf19_checks.json').write_text(json.dumps(result,indent=2))
    print(result)
checks()

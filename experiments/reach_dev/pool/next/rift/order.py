import os
from pathlib import Path
from .plan import grid,read,SEEDS,MODELS,hashed
HERE=Path(__file__).parent
MODE=os.getenv('BRANCH_MODE','full')
if MODE not in ('fast','full','smoke'): raise ValueError(MODE)
STAGE={'what':'test'}
DATA={d:read(Path(d+'_prompts.jsonl')) for d in SEEDS}
PLAN=grid(DATA,MODE)
WHOLE=grid(DATA,'full')
BLOCKS=[(d,d) for d in PLAN]
ALL=[(d,d) for d in WHOLE]
def rows(level): return {r['id']:r for r in DATA[level]}
def cells(block): return PLAN[block]
def planned(block): return WHOLE[block]
def smoke(): return [c for group in PLAN.values() for c in group[:2]]
def cost(model,level,arm): return {'open':20,'inftest':80,'covtest':30}.get(level,18)
def check():
    if {k:len(v) for k,v in DATA.items()}!=dict(A=301,open=30,Q=496,covtest=95,inftest=50):
        raise ValueError('unexpected prompts')
    for d,values in DATA.items():
        if any(set(r)!={'id','query' if d in ('inftest','open') else 'question'} for r in values):
            raise ValueError('unexpected fields')
        if len(rows(d))!=len(values): raise ValueError('duplicate prompt')
    for mode in ('smoke','fast','full'):
        g=grid(DATA,mode)
        print(mode, {k:len(v) for k,v in g.items()},sum(map(len,g.values())),'cells')
    print('Mode',MODE,'| actual work',sum(map(len,PLAN.values())))
    return sum(PLAN.values(),[])
if __name__=='__main__':check()

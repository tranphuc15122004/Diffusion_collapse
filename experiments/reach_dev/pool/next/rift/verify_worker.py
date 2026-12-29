import sys,runpy,os,json
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200_arms
from experiments.reach_dev.pool.next.rift import order, b200_work, checkpoint
from experiments.reach_dev.pool.m3lf import run
fake = runpy.run_path(os.environ['F']+'/fake.py')
m=sys.argv[1]
level=sys.argv[2] if len(sys.argv)>2 else 'A'
kit=fake['kit'](m,{'abcdefghijklmnop':.97,'zz':.03} if level=='inftest' else {'gdoc':.4,'gmeet':.25,'gsheet':.15,'zoom':.12,'zip':.08})
run.SIZE.update(dev50=(16,8),infchat=(16,8),inftest=(16,8),covtest=(16,8),covsentence=(16,8))
b200_arms.setup=lambda *_:kit
# Limit CPU test to short fake inputs, keep production SEEDS and routing
get=order.rows
def short(level):
    return {i:dict(v,**({'query':'Name one.'} if 'query' in v else {'question':'Name one.'})) for i,v in get(level).items()}
order.rows=short
import torch
torch.set_num_threads(3)
import io
import torch
torch.cuda.get_device_name=lambda: "fake"
torch.cuda.memory_allocated=lambda: 0
sys.stdin=io.StringIO(json.dumps([list(c[1:]) for c in order.cells(level)[:2] if c[0]==m])+'\n')
b200_work.main(m,'')

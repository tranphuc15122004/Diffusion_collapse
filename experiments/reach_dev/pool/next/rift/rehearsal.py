"""Run from a disposable unpacked archive with fake worker fixtures. Never touches a GPU result folder."""
import importlib,json,os,sys,shutil
from pathlib import Path
from experiments.reach_dev.pool.next.rift import order,run,plan,checkpoint,pack
from experiments.reach_dev.pool.lfcode import b200
fixture=Path(sys.argv[1])
out=Path('ket_qua_rift')
assert not out.exists(), 'Only use a clean temporary extraction'
examples={m:json.loads((fixture/f'sim-{m}.jsonl').read_text().splitlines()[-1])['row'] for m in plan.MODELS}
class Models(dict):
    busy=False
    lost={}
    def __init__(self):super().__init__(llada='fake',dream='fake')
run.Models=Models
b200.cards=lambda:['0']
b200.free=lambda c:(180,190)
def go(self,levels,models,slots,dest,after,title):
    done=self.done(dest)
    with (out/dest).open('a') as f:
        for k,group in enumerate(levels):
            for c in group:
                if c in done:continue
                done.add(c);made.append(c)
                m,d,a,s,i=c
                res={}
                for name in plan.arms(d):
                    src=examples[m]['results'][name]
                    res[name]=dict(src,drafts={str(x):src['drafts']['1402'] for x in plan.SEEDS[d]})
                r=dict(results=res,execution=list(res),timing_seed=plan.SEEDS[d][0],data=d,arm=a,seed=s,model=m,id=i)
                checkpoint.validate(r)
                print(json.dumps(r),file=f,flush=True)
            after(k)
b200.Run.go=go
def embed(out):
    sim={f"{r['model']}|inftest|{a}|{s}|{r['id']}":[[1 if i==j else .5 for i in range(8)] for j in range(8)]
         for r in pack.rows(out/'cells.jsonl') if r['data']=='inftest' for a,x in r['results'].items() for s in x['drafts']}
    assert len(sim)==2000
    (out/'sims.json').write_text(json.dumps(sim))
run.paired.embed=embed
for mode,n in [('smoke',4),('fast',66),('full',1874),('full',0)]:
    os.environ['BRANCH_MODE']=mode
    importlib.reload(order)
    made=[]
    run.main(out)
    assert len(made)==n,(mode,len(made))
    if mode=='fast':
        shutil.copy(out/'ket_qua_rift.tar.gz',fixture/'fast-mock.tar.gz')
        with (out/'cells.jsonl').open('ab') as f:f.write(b'{"x":"\xe1')
    print('PASS',mode,n)
assert len(checkpoint.resume(out))==1944
shutil.copy(out/'ket_qua_rift.tar.gz',fixture/'full-mock.tar.gz')
(out/'package.sha256').write_text('invalid')
try:checkpoint.resume(out)
except ValueError:print('PASS reject wrong version')
else:raise AssertionError()

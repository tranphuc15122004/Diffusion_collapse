"""One model per process. First call of the isolated latency phase warms all paths."""
import sys,os,json,traceback,time
def main(name,path):
    out=os.fdopen(os.dup(1),'w')
    os.dup2(2,1)
    import torch
    from . import arms,plan
    def send(**x): print(json.dumps(x,allow_nan=False),file=out,flush=True)
    arms.install()
    kit=arms.core.setup(name,path)
    cov={r['id']:r for r in arms.run_night.load('covtest')}
    dev=arms.run_night.load('dev50')[0]
    items=plan.items()
    warm=False
    send(ready=name,device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}',gigabytes=round(torch.cuda.memory_allocated()/1e9,1))
    for line in sys.stdin:
        for cell in json.loads(line):
            level,arm,seed,i=cell
            try:
                if level=='C' and not warm:
                    for a in ('listonly','openfirst','egi_paper','tlc_off32'):
                        arms.generate(kit,dev,107,a,'C')
                    torch.cuda.synchronize()
                    warm=True
                item=cov[i] if level in ('C','F','T') else items[i]
                row=arms.generate(kit,item,seed,arm,level)
                send(cell=cell,row=row)
            except Exception as exc:
                send(cell=cell,error=traceback.format_exc()[-3000:],memory=isinstance(exc,torch.OutOfMemoryError))
                torch.cuda.empty_cache()
if __name__=='__main__': main(*sys.argv[1:])

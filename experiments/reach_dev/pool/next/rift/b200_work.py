import json,os,sys,traceback

def main(name,path):
    out=os.fdopen(os.dup(1),'w');os.dup2(2,1)
    import torch
    from experiments.reach_dev.pool.lfcode import b200_arms as core
    from . import order,engine,checkpoint
    def send(**x): print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=out,flush=True)
    kit=core.setup(name,path)
    items={d:order.rows(d) for d in order.DATA}
    send(ready=name,device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}',gigabytes=round(torch.cuda.memory_allocated()/1e9,1))
    for line in sys.stdin:
        for cell in json.loads(line):
            d,a,s,i=cell
            try:
                with torch.inference_mode():
                    row=dict(engine.generate(kit,d,items[d][i]),model=name,data=d,arm=a,seed=s,id=i)
                checkpoint.validate(row)
                send(cell=cell,row=row)
            except Exception as e:
                send(cell=cell,error=traceback.format_exc()[-3000:],memory=isinstance(e,torch.OutOfMemoryError))
                torch.cuda.empty_cache()
if __name__=='__main__': main(*sys.argv[1:3])

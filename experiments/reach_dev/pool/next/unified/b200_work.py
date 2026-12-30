"""One model per process. Reads lists of [set, arm, seed, id], answers with one row for each. It never opens gold.json. usage: python -m experiments.reach_dev.pool.next.unified.b200_work model path"""
import json, os, sys, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w'); os.dup2(2, 1)  # whatever a library prints goes to the log
    if name == 'sdar': sys.path.insert(0, os.environ['SDAR_RUNTIME'])  # its code needs another version of transformers
    import torch
    from experiments.reach_dev.pool.next.unified import arms, plan
    send = lambda **x: print(json.dumps(x, allow_nan=False, ensure_ascii=False), file=out, flush=True); kit = arms.setup(name, path)
    send(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            data, arm, seed, i = cell
            try: send(cell=cell, row=dict(arms.generate(kit, plan.questions()[data][i], seed, arm, plan.seeds(data, seed)), model=name, data=data, arm=arm, seed=seed, id=i))
            except Exception as e: send(cell=cell, error=traceback.format_exc()[-3000:], memory=isinstance(e, torch.OutOfMemoryError)); torch.cuda.empty_cache()


if __name__ == '__main__': main(*sys.argv[1:3])

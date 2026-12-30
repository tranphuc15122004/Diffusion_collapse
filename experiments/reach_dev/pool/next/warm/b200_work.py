"""One model per process. Reads lists of [set, arm, seed, id], answers with one row for each. usage: python -m experiments.reach_dev.pool.next.warm.b200_work model path"""
import json, os, sys, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w'); os.dup2(2, 1)  # whatever a library prints goes to the log
    import torch
    from experiments.reach_dev.pool.next.warm import arms, plan
    send = lambda **x: print(json.dumps(x, allow_nan=False, ensure_ascii=False), file=out, flush=True); kit = arms.setup(name, path); Q = plan.questions()
    send(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            data, arm, seed, i = cell
            try:
                q = Q[data][i]; row = arms.clocked(kit, q, seed, arm, next(iter(Q[data].values()))) if data.startswith('clock') else arms.generate(kit, q, seed, arm, plan.saved()[name, data, seed, i] if arm == 'check_lead' else None)
                send(cell=cell, row=dict(row, model=name, data=data, arm=arm, seed=seed, id=i))
            except Exception as e: send(cell=cell, error=traceback.format_exc()[-3000:], memory=isinstance(e, torch.OutOfMemoryError)); torch.cuda.empty_cache()


if __name__ == '__main__': main(*sys.argv[1:3])

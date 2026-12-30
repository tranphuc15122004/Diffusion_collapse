"""One model per process. Reads lists of [set, arm, seed, id], answers with one row for each. usage: python -m experiments.reach_dev.pool.next.warm_egi.b200_work model path"""
import json, os, sys, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w'); os.dup2(2, 1)  # whatever a library prints goes to the log
    import torch
    from experiments.reach_dev.pool.next.warm import arms
    from experiments.reach_dev.pool.next.warm_egi import plan
    send = lambda **x: print(json.dumps(x, allow_nan=False, ensure_ascii=False), file=out, flush=True); kit = arms.setup(name, path); Q = plan.questions()
    send(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            data, arm, seed, i = cell
            try: send(cell=cell, row=dict(arms.generate(kit, Q[data][i], seed, 'check_lead', plan.saved()[name, data, seed, i]), model=name, data=data, arm=arm, seed=seed, id=i))  # the same job as for the drafts of Prefix, on other texts
            except Exception as e: send(cell=cell, error=traceback.format_exc()[-3000:], memory=isinstance(e, torch.OutOfMemoryError)); torch.cuda.empty_cache()


if __name__ == '__main__': main(*sys.argv[1:3])

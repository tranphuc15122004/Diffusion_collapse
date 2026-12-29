"""One model per process. Reads lists of [half, arm, seed, id], answers with one row for each. usage: python -m experiments.reach_dev.pool.next.twoway.b200_work model path"""
import json, os, sys, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w'); os.dup2(2, 1)  # whatever a library prints goes to the log
    import torch
    from experiments.reach_dev.pool.lfcode import b200_arms as core
    from experiments.reach_dev.pool.next.twoway import job, plan
    send = lambda **x: print(json.dumps(x, allow_nan=False, ensure_ascii=False), file=out, flush=True)
    kit = core.setup(name, path); sets = {h: plan.rows(h) for h, _ in plan.BLOCKS}; left = {r['id']: r['say'] for r in plan.lines(f'left_{name}.jsonl')}
    send(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            half, arm, seed, i = cell
            try: send(cell=cell, row=dict(job.one(kit, sets[half][i], left.get(i, []), arm == 'again'), model=name, data=half, arm=arm, seed=seed, id=i))
            except Exception as e:
                send(cell=cell, error=traceback.format_exc()[-3000:], memory=isinstance(e, torch.OutOfMemoryError)); torch.cuda.empty_cache()


if __name__ == '__main__': main(*sys.argv[1:3])

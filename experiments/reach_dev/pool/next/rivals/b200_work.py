"""One model per process. Reads lists of [half, arm, seed, id], answers with one row for each. usage: python -m experiments.reach_dev.pool.next.rivals.b200_work model path"""
import json, os, sys, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w'); os.dup2(2, 1)  # whatever a library prints goes to the log
    import torch
    from experiments.reach_dev.pool.lfcode import b200_arms as core
    from experiments.reach_dev.pool.next.rivals import plan
    from experiments.reach_dev.pool.position import arms
    from experiments.reach_dev.pool.qampari.plan import ASK
    send = lambda **x: print(json.dumps(x, allow_nan=False, ensure_ascii=False), file=out, flush=True); kit = core.setup(name, path); arms.install()  # EGI and Det are the frozen code of the paper; egi_check is the arm of pool/position
    send(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            half, arm, seed, i = cell
            try:
                r = plan.rows(half)[i]; row = core.generate(kit, dict(id=i, split='dev', dataset='coverageqa', question=f"{r['question']} {ASK}"), seed, arm, 'dev50'); send(cell=cell, row=dict(texts=row['texts'], seconds=row['seconds'], cost=row['cost'], place=row.get('place'), model=name, data=half, arm=arm, seed=seed, id=i))
            except Exception as e:
                send(cell=cell, error=traceback.format_exc()[-3000:], memory=isinstance(e, torch.OutOfMemoryError)); torch.cuda.empty_cache()


if __name__ == '__main__': main(*sys.argv[1:3])

"""One model per process: a diffusion model that writes drafts, or a judge that rates texts. Reads lists of [set, arm, seed, id], answers with one row for each. usage: python -m experiments.reach_dev.pool.next.rate.b200_work model path"""
import json, os, sys, time, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w'); os.dup2(2, 1)  # whatever a library prints goes to the log
    import torch
    from experiments.reach_dev.pool.next.rate import plan
    if name in plan.JUDGES:
        from experiments.reach_dev.pool.next.rate.judge import Judge
        judge = Judge(name, path)

        def do(data, arm, seed, i):
            T, start = plan.questions()[data][i], time.monotonic(); rows = judge.rate(T); assert len(rows) == len(T)
            return dict(rates=[dict(id=t['id'], **r) for t, r in zip(T, rows)], seconds=round(time.monotonic() - start, 2))
    else:
        from experiments.reach_dev.pool.next.unified import arms
        kit = arms.setup(name, path); do = lambda data, arm, seed, i: arms.generate(kit, plan.questions()[data][i], seed, arm, plan.seeds(data, seed))
    send = lambda **x: print(json.dumps(x, allow_nan=False, ensure_ascii=False), file=out, flush=True)
    send(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            data, arm, seed, i = cell
            try: send(cell=cell, row=dict(do(data, arm, seed, i), model=name, data=data, arm=arm, seed=seed, id=i))
            except Exception as e: send(cell=cell, error=traceback.format_exc()[-3000:], memory=isinstance(e, torch.OutOfMemoryError)); torch.cuda.empty_cache()


if __name__ == '__main__': main(*sys.argv[1:3])

"""One model per process. Reads lists of [set, arm, seed, id], answers with one row for each. usage: python -m experiments.reach_dev.pool.scout_run.b200_work model path"""
import json, os, sys, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w')
    os.dup2(2, 1)  # whatever a library prints goes to the log
    import torch
    from experiments.reach_dev.pool.confirm import arms as confirm
    from experiments.reach_dev.pool.lfcode import b200_arms as core, run_night
    from experiments.reach_dev.pool.position import arms as position
    from experiments.reach_dev.pool.scout_batch import arms as batch
    from . import moving, order
    send = lambda **x: print(json.dumps(x, allow_nan=False), file=out, flush=True)
    position.install()
    confirm.install()
    core.HOT.update({f'hot{i}': i for i in range(16)})
    moving.install()
    kit, sets = core.setup(name, path), {}

    def question(level, i):
        if level not in sets:
            sets[level] = order.questions('E') if level == 'E' else {r['id']: r for r in run_night.load('covtest' if level == 'T' else level)}
        return sets[level][i]
    send(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            level, arm, seed, i = cell
            try:
                raw = question(level, i)
                moving.MODE.update(both=level == 'E', skip=level != 'E' and (level, seed) not in order.FULL)
                row = batch.generate(kit, raw, seed, arm, level) if level in ('E', 'T') else core.generate(kit, raw, seed, arm, level)
                if row.get('fixed'):
                    row['fixed'] = {k: row['fixed'][k] for k in ('texts', 'ids', 'kind', 'look_rows', 'options')} | dict(arm='openfirst')
                    batch.score(row['fixed'], raw, level)
                send(cell=cell, row=row)
            except Exception as e:
                send(cell=cell, error=traceback.format_exc()[-3000:], memory=isinstance(e, torch.OutOfMemoryError))
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main(*sys.argv[1:3])

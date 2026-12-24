"""One worker of b200.py: holds one model and answers cells. Every line of stdin is a json list of cells [data, arm, seed, id]; every finished cell gives one json line on stdout.
usage: python -m experiments.reach_dev.pool.lfcode.b200_work model path"""
import json, os, sys, time, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w')
    os.dup2(2, 1)  # whatever a library prints goes to the log, never between two results

    def say(**r):
        out.write(json.dumps(r) + '\n')
        out.flush()
    import torch
    from experiments.reach_dev.pool.lfcode import b200_arms as arms, run_night
    kit, items = arms.setup(name, path), {}
    say(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            data, arm, seed, i = cell
            try:
                if data not in items:
                    items[data] = {r['id']: r for r in run_night.load(data)}
                row = arms.generate(kit, items[data][i], seed, arm, data)
            except Exception as e:
                say(cell=cell, error=traceback.format_exc()[-1800:], memory=isinstance(e, torch.OutOfMemoryError))
                torch.cuda.empty_cache()
            else:
                say(cell=cell, row=row)


if __name__ == '__main__':
    main(*sys.argv[1:3])

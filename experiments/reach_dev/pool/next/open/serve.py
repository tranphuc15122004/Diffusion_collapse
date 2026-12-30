"""python serve.py MODEL: loads one model, then runs the files of jobs/ one after the other, each once: main(kit, name). Ends when the file `over` appears, or with ONCE=1 when its jobs are done."""
import os, runpy, sys, time, traceback
from pathlib import Path
import torch
name = sys.argv[1].split(':')[0]; tag = sys.argv[1].replace(':', '')
while not Path(f'models/{name}.ok').exists(): time.sleep(2)
from experiments.reach_dev.pool.lfcode import b200_arms
start = time.time(); kit = b200_arms.setup(name, Path('models') / name); kit.tag = tag
print('LOADED', tag, round(time.time() - start), 's', flush=True)
while not Path('over').exists():
    for job in sorted(Path('jobs').glob('*.py')):
        mark = job.with_suffix('.' + tag)
        if mark.exists(): continue
        start = time.time()
        try: runpy.run_path(str(job))['main'](kit, name); mark.write_text('done')
        except Exception: traceback.print_exc(); mark.write_text('FAILED')
        print('JOB', job.name, tag, mark.read_text(), round(time.time() - start), 's', flush=True); torch.cuda.empty_cache()
    if os.environ.get('ONCE'): break  # one model after the other on a small card: seq.sh loads the next one
    time.sleep(1)

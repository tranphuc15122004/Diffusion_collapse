"""Entry point executed in the current Colab Jupyter kernel."""
import json,os,subprocess,sys,tarfile,time
from pathlib import Path
root=Path('/content/pac18')
lf=root/'lf19'
pid=lf/'pid'
def current_job():
    if not pid.is_file():return False
    try:
        command=Path('/proc/'+pid.read_text()+'/cmdline').read_bytes()
        return b'experiments.reach_dev.leftloop.' in command
    except FileNotFoundError:
        return False
running=current_job()
if not running:
    with tarfile.open('/content/lf19_in.tgz') as arc:
        for entry in arc:
            if not entry.isfile(): continue
            if entry.name.startswith('lf19/') and entry.name!='lf19/plan.json' and (root/entry.name).exists():
                continue
            arc.extract(entry,root,filter='data')
phase=json.loads((lf/'plan.json').read_text())['phase']
state=lf/phase
state.mkdir(exist_ok=True)
def finished():
    path=state/'progress.json'
    return path.exists() and json.loads(path.read_text())['state']=='DONE'
if not running and not finished():
    env=dict(os.environ,PYTHONPATH=str(root/'deps'),HF_HUB_DISABLE_XET='1',
        HF_HUB_DOWNLOAD_TIMEOUT='100',HF_HUB_DISABLE_PROGRESS_BARS='1',USE_TF='0',TOKENIZERS_PARALLELISM='false')
    with (state/'job.log').open('a') as log:
        proc=subprocess.Popen([sys.executable,'-u','-m','experiments.reach_dev.leftloop.boot'],env=env,cwd=root,
           stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    pid.write_text(str(proc.pid))
    print('STARTED',phase,proc.pid,flush=True)
if not finished():
    print('Following',phase,pid.read_text(),flush=True)
    with (state/'job.log').open('r',errors='replace') as stream:
        while current_job():
            new=stream.read()
            if new: print(new[-900:],flush=True)
            time.sleep(4)
        print(stream.read()[-900:],flush=True)
    if not finished():raise RuntimeError('Check '+str(state/'job.log'))
print('PHASE_DONE',phase,flush=True)

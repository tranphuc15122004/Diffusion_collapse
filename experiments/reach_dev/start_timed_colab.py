from pathlib import Path
import os,subprocess,sys
root=Path('/content/pac18')
run=root/'timed18'
run.mkdir(exist_ok=True)
pid=run/'pid'
if pid.exists() and Path('/proc/'+pid.read_text()).exists():
    print('Still running',pid.read_text())
else:
    with (run/'job.log').open('a') as f:
        job=subprocess.Popen([sys.executable,'-u','-m','experiments.reach_dev.timed'],cwd=root,
              env=dict(os.environ,PYTHONPATH=str(root/'deps'),HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0'),
              stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    pid.write_text(str(job.pid))
    print('Remote PID',job.pid)

"""Execute on an assigned GPU. Resume the immutable sweep once the checkpoint is staged."""
import sys,os,subprocess
from pathlib import Path
root=Path('/content/pac18')
state=root/('round2' if (root/'round2/config.json').exists() else 'sweep18')
assert len(list((root/'cells').glob('*.json')))==600
assert len(list((root/'timed18/cells').glob('*.json')))==180
pid=state/'resume_pid'
if pid.exists() and Path('/proc/'+pid.read_text()).exists():
    print('Already running',pid.read_text())
else:
    boot="""
import os,sys,subprocess,torch,time,traceback,json
from pathlib import Path
try:
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    assert torch.cuda.is_bf16_supported()
    if not Path('deps/transformers').exists():
        subprocess.check_call([sys.executable,'-m','pip','install','--quiet','--target','deps','--no-deps',
             'transformers==4.57.6','huggingface_hub==0.36.2','tokenizers==0.22.2'])
        os.execv(sys.executable,[sys.executable,'-u','-c',sys.argv[1],sys.argv[1]])
    from huggingface_hub import snapshot_download
    from experiments.reach_dev.rollout import REV
    for i in range(5):
        try:
            print(snapshot_download('GSAI-ML/LLaDA-8B-Instruct',revision=REV,allow_patterns=['*.py','*.json','*.safetensors','*.model','*.txt','*.jinja'],max_workers=4),flush=True)
            break
        except Exception:
            if i==4: raise
            traceback.print_exc()
            time.sleep(12)
    os.environ['HF_HUB_OFFLINE']='1'
    module='round2' if Path('round2/config.json').exists() else 'sweep'
    subprocess.check_call([sys.executable,'-u','-m','experiments.reach_dev.'+module])
    print('RESUME_DONE',flush=True)
except BaseException:
    (Path('round2' if Path('round2/config.json').exists() else 'sweep18')/'resume_error.txt').write_text(traceback.format_exc())
    raise
"""
    env=dict(os.environ,PYTHONPATH=str(root/'deps'),HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='90',
             HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false',USE_TF='0')
    with (state/'job.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u','-c',boot,boot],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    pid.write_text(str(p.pid))
    print('Started on Colab',p.pid)

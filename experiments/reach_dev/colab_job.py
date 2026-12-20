"""Run in a fresh Colab kernel after uploading pac18.tar.gz."""
import os
from pathlib import Path
import subprocess
import sys
import tarfile

root = Path('/content/pac18')
root.mkdir(exist_ok=True)
with tarfile.open('/content/pac18.tar.gz') as pkg:
    pkg.extractall(root, filter='data')
import shutil
shutil.copyfile('/content/compare.py', root/'experiments/reach_dev/compare.py')
code = """
from pathlib import Path
import importlib.metadata as md
import os, subprocess, sys, time, traceback
import torch
print(torch.cuda.get_device_name(), torch.__version__, flush=True)
if not torch.cuda.is_bf16_supported():
    raise RuntimeError('Need BF16')
if not Path('deps/transformers').exists():
    subprocess.check_call([sys.executable,'-m','pip','install','--quiet','--target','deps',
          '--no-deps','transformers==4.57.6','huggingface_hub==0.36.2','tokenizers==0.22.2'])
    # Start a new interpreter after --target creates the import directory.
    os.execv(sys.executable, [sys.executable,'-u','-c',sys.argv[2],sys.argv[1],sys.argv[2]])
import transformers, tokenizers
print('versions',transformers.__version__,tokenizers.__version__,transformers.__file__,flush=True)
from huggingface_hub import snapshot_download
REV = '08b83a6feb34df1a6011b80c3c00c7563e963b07'
for i in range(4):
    try:
        directory = snapshot_download('GSAI-ML/LLaDA-8B-Instruct', revision=REV,
            allow_patterns=['*.py','*.json','*.safetensors','*.model','*.txt','*.jinja'],
            max_workers=4)
        print(directory,flush=True)
        break
    except Exception:
        if i==3:
            raise
        traceback.print_exc()
        time.sleep(10)
os.environ['HF_HUB_OFFLINE']='1'
def run(task, arg, *args, report=None):
    cmd = [sys.executable,'-u','-m','experiments.reach_dev.'+task,arg,*args]
    if report:
        with open(report,'w') as f:
            subprocess.check_call(cmd, stdout=f)
    else:
        subprocess.check_call(cmd)
run('rollout','cells')
run('compare','cells',report='rollout.json')
run('fork','llada','fork.jsonl')
run('analyze','fork.jsonl',report='fork_summary.json')
Path('complete').touch()
"""
env = dict(os.environ, PYTHONPATH=str(root/'deps'), HF_HUB_DISABLE_XET='1',
           HF_HUB_DISABLE_PROGRESS_BARS='1', HF_HUB_DOWNLOAD_TIMEOUT='90',
           TOKENIZERS_PARALLELISM='false')
wrapper = """from pathlib import Path
import sys, traceback
try:
    exec(sys.argv[1])
except BaseException:
    traceback.print_exc()
    Path('failed').touch()
    raise SystemExit(1)
"""
if not (root/'started').exists():
    with (root/'run.log').open('a') as f:
        proc = subprocess.Popen([sys.executable,'-u','-c',wrapper,code,wrapper], env=env, cwd=root,
                                start_new_session=True, stdout=f, stderr=f)
    (root/'started').write_text(str(proc.pid))
print('LLaDA process', (root/'started').read_text())

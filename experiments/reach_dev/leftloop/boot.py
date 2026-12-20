import os,sys,subprocess,time,traceback,torch
from pathlib import Path
assert 'A100' in torch.cuda.get_device_name()
print(torch.cuda.get_device_name(),flush=True)
if not Path('deps/transformers').exists():
    subprocess.check_call([sys.executable,'-m','pip','install','--target','deps','--quiet','--no-deps',
        'transformers==4.57.6','huggingface_hub==0.36.2','tokenizers==0.22.2'])
    os.execv(sys.executable,[sys.executable,'-u','-m','experiments.reach_dev.leftloop.boot'])
from huggingface_hub import snapshot_download
from ..rollout import REV
for i in range(5):
    try:
        print(snapshot_download('GSAI-ML/LLaDA-8B-Instruct',revision=REV,allow_patterns=['*.py','*.json','*.safetensors','*.model','*.txt','*.jinja'],max_workers=4),flush=True)
        break
    except Exception:
        if i==4:raise
        traceback.print_exc()
        time.sleep(10)
os.environ['HF_HUB_OFFLINE']='1'
os.execv(sys.executable,[sys.executable,'-u','-m','experiments.reach_dev.leftloop.run'])

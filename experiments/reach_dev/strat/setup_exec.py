import os, subprocess
os.makedirs('/content/pac18', exist_ok=True)
os.chdir('/content/pac18')
subprocess.run('tar -xzf /content/base.tgz src configs data experiments && tar -xzf /content/strat.tgz && tar -xzf /content/done.tgz && cp /content/split_manifest.json configs/ && cp /content/coverageqa.jsonl data/frozen/', shell=True, check=True)
import torch
assert torch.cuda.is_bf16_supported()
env = dict(os.environ, PYTHONPATH='/content/pac18:/content/pac18/deps', USE_TF='0', HF_HUB_DISABLE_XET='1',
           HF_HUB_DISABLE_PROGRESS_BARS='1', TOKENIZERS_PARALLELISM='false', OPENBLAS_NUM_THREADS='1')
cmd = ('pip install --target deps --quiet --no-deps transformers==4.57.6 huggingface_hub==0.36.2 tokenizers==0.22.2 && '
       'python3 -u -m experiments.reach_dev.strat.run /content/pac18/strat_cells --seeds 404 505 --minutes 65')
subprocess.Popen(['bash', '-c', cmd], env=env, stdout=open('/content/strat.log', 'w'), stderr=subprocess.STDOUT,
                 start_new_session=True)
print('STARTED', torch.cuda.get_device_name())

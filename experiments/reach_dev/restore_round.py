"""Run inside a fresh Colab VM after uploading both archives. Never edit old cell results."""
from pathlib import Path
import tarfile,hashlib,json,os,sys,subprocess
base=Path('/content/pac18')
base.mkdir(exist_ok=True)
with tarfile.open('/content/llada18xfer.tar.gz') as t:
    t.extractall(base,filter='data')
ck=Path('/content/llada_sweep_backup.tar.gz')
if not ck.is_file(): ck=Path('/content/recovered18/checkpoint.tar.gz')
with tarfile.open(ck) as t:
    for m in t:
        if not m.isfile() or not m.name.startswith('sweep18/'): continue
        if not (base/m.name).exists(): t.extract(m,base,filter='data')
config=json.loads((base/'sweep18/config.json').read_text())
srcs=[base/'experiments/reach_dev'/(n+'.py') for n in ('sweep','sweep_policy','rollout','compare','policy','timed')]
version=hashlib.sha256(b''.join(p.read_bytes() for p in srcs)).hexdigest()
print('same version',version==config['version'])
assert version==config['version']
print('counts',*[len(list((base/p).glob('*.json'))) for p in ('cells','timed18/cells','sweep18/cells')])

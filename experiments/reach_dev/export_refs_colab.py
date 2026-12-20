"""Copy reference outputs needed for paired analysis. Run on the current Colab VM."""
from pathlib import Path
import os,tarfile,hashlib,shutil
root=Path('/content/pac18')
drive=Path('/content/drive/MyDrive/Diffusion_collapse/llada_methods_20261218')
assert drive.is_dir()
cells=sorted((root/'cells').glob('*.json'))
assert len(cells)==600
with tarfile.open(root/'matched_references.tar.gz','w:gz') as output:
    for p in cells:
        output.add(p,arcname='cells/'+p.name)
    for p in ('sweep.py','sweep_policy.py','timed.py','rollout.py','policy.py','compare.py'):
        output.add(root/'experiments/reach_dev'/p,arcname='experiments/reach_dev/'+p)
tmp=drive/'matched_references.tar.gz.part'
shutil.copyfile(root/'matched_references.tar.gz',tmp)
os.replace(tmp,drive/'matched_references.tar.gz')
assert (root/'matched_references.tar.gz').read_bytes()==(drive/'matched_references.tar.gz').read_bytes()
print('Verified',len(cells),'reference batches')

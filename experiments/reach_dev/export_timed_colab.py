"""Package the last complete cells and their paired report on the Colab VM."""
from pathlib import Path
import tarfile
import os,shutil
base=Path('/content/pac18')
run=base/'timed18'
out=base/'timed18.tar.gz'
tmp=out.with_suffix('.tmp')
with tarfile.open(tmp,'w:gz') as f:
    for p in sorted(run.rglob('*')):
        if p.is_file() and p.suffix in ('.log','.json'):
            f.add(p,arcname=p.relative_to(base))
    for module in ('timed','rollout','compare','policy'):
        f.add(base/'experiments/reach_dev'/(module+'.py'),arcname='method/'+module+'.py')
os.replace(tmp,out)
print('cells',len(list((run/'cells').glob('*.json'))),out.stat().st_size)
drive=Path('/content/drive/MyDrive')
if drive.is_dir():
    folder=drive/'Diffusion_collapse'/'llada_timed_20261218'
    folder.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(out,folder/'timed18.tar.gz.part')
    os.replace(folder/'timed18.tar.gz.part',folder/'timed18.tar.gz')
    print('Drive archive',folder)

"""Run paired diagnostics from a remote notebook. Only bundle a complete, balanced sweep."""
import os,sys,subprocess,shutil,tarfile,json
from pathlib import Path
base=Path('/content/pac18')
assert len(list((base/'sweep18/cells').glob('*.json')))==960
assert json.loads((base/'sweep18/progress.json').read_text())['state']=='COMPLETE'
out=base/'audit18'
out.mkdir(exist_ok=True)
for note in ('paired_audit','detail_colab'):
    with (out/(note+'.txt')).open('w') as log:
        subprocess.run([sys.executable,str(base/'experiments/reach_dev'/(note+'.py'))],stdout=log,cwd=base,check=True)
report=json.loads((out/'audit.json').read_text())
assert report['seeds']=={'101':30,'202':30} and report['matched']==60
assert report['screen']['selected']==report['screen']['locked']
print(report['screen'])
with tarfile.open(base/'audit18.tar.gz','w:gz') as bundle:
    bundle.add(out,arcname='audit18')
backup=Path('/content/drive/MyDrive/Diffusion_collapse/llada_methods_20261218')
if backup.is_dir():
    shutil.copyfile(base/'audit18.tar.gz',backup/'audit18.tmp')
    os.replace(backup/'audit18.tmp',backup/'audit18.tar.gz')
    print('Saved audit on Drive')

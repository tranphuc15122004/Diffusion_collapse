"""Read the Drive backup without changing it. Build a transfer bundle on Colab."""
import hashlib,json,tarfile,shutil
from pathlib import Path
from collections import Counter
root=Path('/content/drive/MyDrive/Diffusion_collapse/llada_methods_20261218')
out=Path('/content/recovered18')
out.mkdir(exist_ok=True)
assert root.is_dir(), 'Drive backup not visible'
for name in ['progress.json','config.json','checkpoint.tar.gz','selection.json','report.json','RESULTS.md','errors.json']:
    p=root/name
    if p.is_file(): shutil.copyfile(p,out/name)
print((out/'progress.json').read_text()[:450])
config=json.loads((out/'config.json').read_text())
arms=list(config['arms'])
pairs=set()
counter=Counter()
with tarfile.open(out/'checkpoint.tar.gz') as archive:
    for m in archive:
        if not m.isfile(): continue
        path=Path(m.name)
        assert not path.is_absolute() and '..' not in path.parts
        if path.parent!=Path('sweep18/cells'): continue
        r=json.load(archive.extractfile(m))
        assert r['version']==config['version'] and r['arm'] in arms and r['seed'] in [101,202]
        assert r['nfe']==32 and len(r['groups'])==8 and all(len(z)==64 for z in r['ids'])
        k=(r['seed'],r['id'],r['arm'])
        assert k not in pairs
        pairs.add(k)
        counter[(r['seed'],r['id'])]+=1
print(len(pairs),'cells',dict(Counter(k[0] for k in pairs)),dict(Counter(counter.values())))
if (out/'selection.json').exists(): print('locked',json.loads((out/'selection.json').read_text())['chosen'])
print('checkpoint sha256',hashlib.sha256((out/'checkpoint.tar.gz').read_bytes()).hexdigest())
with tarfile.open('/content/recovered18.tar.gz','w:gz') as f: f.add(out,arcname='recovered18')

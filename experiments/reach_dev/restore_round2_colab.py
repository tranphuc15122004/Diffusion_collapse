"""Restore complete sweep and the last locally saved round-two block on a new VM."""
from pathlib import Path
import hashlib,json,tarfile
top=Path('/content/pac18')
d=top/'round2'
assert json.loads((top/'sweep18/progress.json').read_text())['state']=='COMPLETE'
assert len(list((top/'sweep18/cells').glob('*.json')))==960
with tarfile.open('/content/round2.remote.tar.gz') as tf:
    for entry in tf:
        if not entry.isfile() or not entry.name.startswith(('round2/','experiments/reach_dev/')):continue
        target=top/entry.name
        if not target.exists():tf.extract(entry,top,filter='data')
        elif entry.name.startswith('experiments/'):assert target.read_bytes()==tf.extractfile(entry).read()
files=[top/'experiments/reach_dev'/(n+'.py') for n in ('round2','round2_policy','rollout','policy','sweep_policy','timed','compare')]
version=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
assert json.loads((d/'config.json').read_text())['version']==version
n=len(list((d/'cells').glob('*.json')))
assert n==json.loads((d/'progress.json').read_text())['n']
print('Verified round2',version,n)

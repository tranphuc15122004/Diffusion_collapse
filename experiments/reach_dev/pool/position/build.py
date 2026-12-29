"""Packs PREREG_POSITION.md into one archive: the archive of the main run on the B200, unchanged, with the files of this folder on top. usage: python experiments/reach_dev/pool/position/build.py        (from the project folder)"""
import hashlib, io, tarfile
from pathlib import Path

HERE, OLD, NEW = Path('experiments/reach_dev/pool/position'), Path('experiments/reach_dev/pool/b200/openfirst_b200.tar.gz'), 'openfirst_vi_tri'
START = {'experiments.reach_dev.pool.lfcode.b200 ket_qua': 'experiments.reach_dev.pool.position.run ket_qua_vi_tri', 'ket_qua/workers.log': 'ket_qua_vi_tri/workers.log', 'b200.log': 'vi_tri.log', 'PREREG_B200.md': 'PREREG_POSITION.md'}

with tarfile.open(OLD) as t:
    content = {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t if m.isfile()}
start = content['run_all.sh'].decode()
for a, b in START.items():
    if a not in start:
        raise SystemExit(f'run_all.sh has changed: {a}')
    start = start.replace(a, b)
content['run_all.sh'] = start.encode()
content['HUONG_DAN.md'] = (HERE / 'HUONG_DAN.md').read_bytes()
for p in (*(p for p in HERE.glob('*.py') if p.name != 'build.py'), HERE / 'PREREG_POSITION.md', Path('experiments/reach_dev/pool/supplement_3090/data/shared_prefix_40.jsonl')):
    content[str(p)] = p.read_bytes()
content.pop('SHA256SUMS')
content['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in sorted(content.items())).encode()
out = HERE / f'{NEW}.tar.gz'
with tarfile.open(out, 'w:gz') as t:
    for n, b in sorted(content.items()):
        i = tarfile.TarInfo(f'{NEW}/{n}')
        i.size, i.mode, i.mtime = len(b), 0o755 if n.endswith('.sh') else 0o644, 1766800000
        t.addfile(i, io.BytesIO(b))
print(len(content), 'files,', round(out.stat().st_size / 1e6, 2), 'MB; home paths in:', [n for n, b in content.items() if b'/Users/' in b] or 'none')

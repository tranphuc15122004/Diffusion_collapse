"""Builds b200_nhieu_dong.tar.gz: launcher, scheduler (7 workers a card, MPS) and frozen code of b200_thu_tu_7, with the job of this folder. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -m experiments.reach_dev.pool.next.lines.bundle"""
import gzip, io, json, tarfile
from experiments.reach_dev.pool.next.backward.bundle import N, sha
from experiments.reach_dev.pool.next.orders import bundle as before
HERE, NAME = N / 'lines', 'b200_nhieu_dong'


def files():
    F = before.files(); [F.pop(n) for n in ('SHA256SUMS', *(f'{N}/orders/{x}.py' for x in ('job', 'plan', 'b200_work', 'run', 'pack')))]
    for n in ('backward/__init__', 'backward/core', *(f'lines/{x}' for x in ('__init__', 'core', 'job', 'plan', 'b200_work', 'run', 'pack'))): F[f'{N}/{n}.py'] = (N / f'{n}.py').read_bytes()
    s = F['run_all.sh'].decode().replace('next.orders.', 'next.lines.').replace('ket_qua_thu_tu', 'ket_qua_nhieu_dong').replace('for d in ../b200_gop3 ', 'for d in ../b200_gop3 ../b200_thu_tu_7 '); assert 'orders' not in s and s.count('next.lines.') == 3
    F['run_all.sh'], F['HUONG_DAN.md'] = s.encode(), (HERE / 'B200.md').read_bytes(); F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build():
    F, target = files(), HERE / f'{NAME}.tar.gz'
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    mark = dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])); (HERE / 'package.json').write_text(json.dumps(mark, indent=1)); print(target, target.stat().st_size, 'bytes', mark)


if __name__ == '__main__': build()

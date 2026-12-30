"""Builds b200_cuoi.tar.gz: launcher, scheduler and frozen code of b200_doi_thu, the partner's code for SDAR and LLaDA2.0-mini, and the jobs of PREREG.md. From the project root:
PYTHONPATH=. python -m experiments.reach_dev.pool.next.final.bundle"""
import gzip, io, json, tarfile
from pathlib import Path
from experiments.reach_dev.pool.next.backward.bundle import N, sha
from experiments.reach_dev.pool.next.rivals import bundle as before
HERE, NAME, POOL = N / 'final', 'b200_cuoi', N.parent
MORE = [HERE / f'{x}.py' for x in ('__init__', 'plan', 'arms', 'b200_work', 'run', 'pack', 'score')] + [N / 'orders/__init__.py', N / 'orders/core.py', Path('src/block_order_sampler.py')] + [POOL / 'block_scout' / f'{x}.py' for x in ('__init__', 'run', 'sdar')] + [POOL / 'supplement_3090' / f'{x}.py' for x in ('__init__', 'datasets', 'supplement_arms')]


def files():
    F = before.files(); [F.pop(n) for n in ['SHA256SUMS', 'questions_dev.jsonl'] + [n for n in F if n.startswith(f'{N}/rivals/')]]
    for p in MORE: assert str(p) not in F; F[str(p)] = p.read_bytes()
    for x in ('questions.jsonl', 'gold.json', 'stored.jsonl.gz', 'PREREG.md'): F[x] = (HERE / x).read_bytes()
    s = F['run_all.sh'].decode().replace('next.rivals.', 'next.final.').replace('ket_qua_doi_thu', 'ket_qua_cuoi').replace('for d in ../b200_gop3 ', 'for d in ../b200_doi_thu ../b200_gop3 '); assert 'rivals' not in s and s.count('next.final.') == 3 and s.count('../b200_doi_thu ') == 1
    F['run_all.sh'], F['HUONG_DAN.md'] = s.encode(), (HERE / 'B200.md').read_bytes(); F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build():
    F, target = files(), HERE / f'{NAME}.tar.gz'
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    mark = dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])); (HERE / 'package.json').write_text(json.dumps(mark, indent=1)); print(target, target.stat().st_size, 'bytes', mark)


if __name__ == '__main__': build()

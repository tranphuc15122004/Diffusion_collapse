"""Builds b200_twig9.tar.gz: the package b200_cuoi with the unified TWIG in it. From the project root: python -m experiments.reach_dev.pool.next.unified.bundle"""
import gzip, io, json, tarfile
from pathlib import Path
from experiments.reach_dev.pool.next.backward.bundle import N, sha
from experiments.reach_dev.pool.next.final import bundle as before
HERE, NAME = N / 'unified', 'b200_twig9'
MORE = [HERE / f'{x}.py' for x in ('__init__', 'plan', 'arms', 'others', 'b200_work', 'run', 'pack', 'similar', 'score')] + [N / 'open' / f'{x}.py' for x in ('leaves', 'lazy', 'fast', 'thrift')] + [N / 'write.py', N / 'orders/core.py']

WIDER = (N / 'write.py', N / 'orders/core.py')  # they know leaves with open cells now; without such a leaf they do what they did


def files():
    F = before.files(); F.pop('SHA256SUMS')
    for p in MORE: assert str(p) not in F or F[str(p)] == p.read_bytes() or p in WIDER, p; F[str(p)] = p.read_bytes()
    for x in ('m3lf/open_text.py',): p = N.parent / x; F.setdefault(str(p), p.read_bytes())
    for x in ('questions.jsonl', 'gold.json', 'stored.jsonl.gz', 'stored_long.json', 'have.jsonl.gz', 'PREREG.md'): F[x] = (HERE / x).read_bytes()
    s = F['run_all.sh'].decode().replace('next.final.', 'next.unified.').replace('ket_qua_cuoi', 'ket_qua_twig').replace('for d in ../b200_doi_thu ', 'for d in ../b200_cuoi ../b200_twig8 ../b200_twig7 ../b200_twig6 ../b200_twig5 ../b200_twig4 ../b200_twig3 ../b200_twig2 ../b200_twig ../b200_doi_thu '); assert s.count('next.unified.') == 3 and s.count('../b200_cuoi ') == 1 and 'next.final' not in s
    F['run_all.sh'], F['HUONG_DAN.md'] = s.encode(), (HERE / 'B200.md').read_bytes(); F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build():
    F, target = files(), HERE / f'{NAME}.tar.gz'
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    mark = dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])); (HERE / 'package.json').write_text(json.dumps(mark, indent=1)); print(target, target.stat().st_size, 'bytes', mark)


if __name__ == '__main__': build()

"""Builds b200_o_trong.tar.gz from the files of b200_twig9: the same frozen code, a plan with the missing cells only, and no accepted answers. From the project root: python -m experiments.reach_dev.pool.next.blank.bundle"""
import gzip, io, json, tarfile
from experiments.reach_dev.pool.next.backward.bundle import N, sha
from experiments.reach_dev.pool.next.unified import bundle as before
HERE, NAME = N / 'blank', 'b200_o_trong'


def files():
    F = before.files()
    with tarfile.open(N / 'unified/b200_twig9.tar.gz') as t: old = {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t}
    assert F == old, 'the code is no longer that of b200_twig9'
    for x in ('SHA256SUMS', 'gold.json', 'stored.jsonl.gz', 'stored_long.json', 'have.jsonl.gz', 'PREREG.md'): F.pop(x)
    for x in ('__init__', 'plan', 'arms', 'b200_work', 'pack', 'similar', 'run'): F[str(N / f'blank/{x}.py')] = (HERE / f'{x}.py').read_bytes()
    F['questions.jsonl'] = b''.join(l for l in F['questions.jsonl'].splitlines(True) if json.loads(l)['set'] in ('q', 'inftest'))
    s = F['run_all.sh'].decode().replace('next.unified.', 'next.blank.').replace('ket_qua_twig', 'ket_qua_o_trong').replace('for d in ../b200_cuoi ', 'for d in ../b200_twig9 ../b200_cuoi '); assert s.count('next.blank.') == 3 and s.count('../b200_twig9 ') == 1
    F['run_all.sh'], F['HUONG_DAN.md'] = s.encode(), (HERE / 'B200.md').read_bytes(); F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build():
    F, target = files(), HERE / f'{NAME}.tar.gz'
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    (HERE / 'package.json').write_text(json.dumps(dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])), indent=1)); print(target, target.stat().st_size, 'bytes', len(F), 'files')


if __name__ == '__main__': build()

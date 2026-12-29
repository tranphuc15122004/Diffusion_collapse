"""Builds b200_hai_chieu.tar.gz from the package gop3 that has already run: same launcher, same scheduler, same frozen code; only the job is new. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -m experiments.reach_dev.pool.next.twoway.bundle"""
import gzip, hashlib, io, json, tarfile
from pathlib import Path
from experiments.reach_dev.pool.next.branch import key
N = Path('experiments/reach_dev/pool/next'); HERE, NAME = N / 'twoway', 'b200_hai_chieu'; FROM = 'b3d5f6175d21e0f6342b48386bc9f20ad42bb51382906fb5d1fbdefdb89d30c9'; sha = lambda b: hashlib.sha256(b).hexdigest()


def left(m):
    """the sixteen answers of the stored list X16 of every question, each in its likeliest spelling, as the model wrote them; whether they are right is not known here"""
    out = []
    for folder in ('gop', 'gop_B'):
        read = lambda k: {r['id']: r for r in map(json.loads, open(N / f'b200/{folder}/{k}_{m}.jsonl'))}; A, J = read('a1'), read('a2')
        for i, a in A.items():
            best = {}
            for f in sorted((f for f in a['tree'] if f['ended']), key=lambda f: f['logp']): best[key(f['text'])] = f['ids']
            out.append(dict(id=i, say=[best[key(J[i]['say'][j])] for j in J[i]['lists']['X16']['at']] if 'X16' in J[i]['lists'] else []))
    return ''.join(json.dumps(r) + '\n' for r in sorted(out, key=lambda r: r['id'])).encode()


def files():
    raw = (N / 'b200/b200_gop3.tar.gz').read_bytes(); assert sha(raw) == FROM, 'not the package that has run'
    with tarfile.open(fileobj=io.BytesIO(raw)) as t: F = {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t if m.isfile()}
    for n in list(F):
        if n.startswith(f'{N}/b200/') or n in ('open_dev.jsonl', 'SHA256SUMS', 'HUONG_DAN.md'): del F[n]
    for n in ('branch.py', 'method.py', 'write.py'): assert F[f'{N}/{n}'] == (N / n).read_bytes(), f'{n} has changed since gop3'
    for n in ('__init__', 'core', 'job', 'plan', 'b200_work', 'run', 'pack'): F[f'{HERE}/{n}.py'] = (HERE / f'{n}.py').read_bytes()
    for m in ('llada', 'dream'): F[f'left_{m}.jsonl'] = left(m)
    s = F['run_all.sh'].decode(); assert s.count('next.b200.order') == 1 and s.count('next.b200.') == 3
    s = s.replace('next.b200.order', 'next.twoway.plan').replace('next.b200.', 'next.twoway.').replace('ket_qua_gop3', 'ket_qua_hai_chieu')
    s = s.replace('P=\nPID=', 'if [ -z "$MODELS_DIR" ]; then for d in ../b200_gop3 ../b200_branch_test ../b200_rift ../b200_1card; do [ -d "$d/models" ] && export MODELS_DIR="$PWD/$d/models" && break; done; fi  # weights that an earlier package has downloaded\nP=\nPID=', 1)
    assert 'gop3' not in s.replace('../b200_gop3', ''); F['run_all.sh'], F['HUONG_DAN.md'] = s.encode(), (HERE / 'B200.md').read_bytes(); F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build():
    F, target = files(), HERE / f'{NAME}.tar.gz'
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    mark = dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])); (HERE / 'package.json').write_text(json.dumps(mark, indent=1)); print(target, target.stat().st_size, 'bytes', mark)


if __name__ == '__main__': build()

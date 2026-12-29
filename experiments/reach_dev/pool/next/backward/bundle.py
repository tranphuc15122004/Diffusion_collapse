"""Builds b200_xuoi_nguoc_4card.tar.gz from the package gop3 that has already run: same launcher, same scheduler, same frozen code; only the job is new. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -m experiments.reach_dev.pool.next.backward.bundle"""
import gzip, hashlib, io, json, math, tarfile
from pathlib import Path
from experiments.reach_dev.pool.next.branch import key
N = Path('experiments/reach_dev/pool/next'); HERE, NAME = N / 'backward', 'b200_xuoi_nguoc_4card'; FROM = 'b3d5f6175d21e0f6342b48386bc9f20ad42bb51382906fb5d1fbdefdb89d30c9'; sha = lambda b: hashlib.sha256(b).hexdigest(); STORED = dict(A=N / 'b200/gop', B=N / 'b200/gop_B')


def stored(m, half):
    """{question: its answers} for the questions that the tree answers: every finished answer of the stored tree, the likeliest first, as dict(key, ids and text of its likeliest spelling, best: the log chance of that spelling,
    p: the chance of all spellings together). Whether an answer is right is not known here"""
    out = {}
    for a in map(json.loads, open(STORED[half] / f'a1_{m}.jsonl')):
        found = {}
        for f in a['tree'] if a['short'] else ():
            k = key(f['text']) if f['ended'] else ''
            if k in ('', '-'): continue
            v = found.setdefault(k, dict(key=k, p=0., best=-math.inf)); v['p'] += math.exp(f['logp'])
            if f['logp'] > v['best']: v.update(ids=f['ids'], text=f['text'], best=f['logp'])
        if len(found) > 1: out[a['id']] = sorted(found.values(), key=lambda v: (-v['p'], v['key']))
    return out


def files():
    raw = (N / 'b200/b200_gop3.tar.gz').read_bytes(); assert sha(raw) == FROM, 'not the package that has run'
    with tarfile.open(fileobj=io.BytesIO(raw)) as t: F = {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t if m.isfile()}
    for n in list(F):
        if n.startswith(f'{N}/b200/') or n in ('open_dev.jsonl', 'SHA256SUMS', 'HUONG_DAN.md'): del F[n]
    for n in ('branch.py', 'method.py', 'write.py'): assert F[f'{N}/{n}'] == (N / n).read_bytes(), f'{n} has changed since gop3'
    for n in ('__init__', 'core', 'job', 'plan', 'b200_work', 'run', 'pack'): F[f'{HERE}/{n}.py'] = (HERE / f'{n}.py').read_bytes()
    for m in ('llada', 'dream'): F[f'left_{m}.jsonl'] = ''.join(json.dumps(dict(id=i, say=[a['ids'] for a in v])) + '\n' for h in 'AB' for i, v in sorted(stored(m, h).items())).encode()
    s = F['run_all.sh'].decode(); assert s.count('next.b200.order') == 1 and s.count('next.b200.') == 3
    s = s.replace('next.b200.order', 'next.backward.plan').replace('next.b200.', 'next.backward.').replace('ket_qua_gop3', 'ket_qua_xuoi_nguoc'); assert s.count('P=\nPID=') == 1
    s = s.replace('P=\nPID=', 'if [ -z "$MODELS_DIR" ]; then for d in ../b200_gop3 ../b200_xuoi_nguoc ../b200_hai_chieu ../b200_branch_test ../b200_rift ../b200_1card; do [ -d "$d/models" ] && export MODELS_DIR="$PWD/$d/models" && break; done; fi  # weights that an earlier package has downloaded\nP=\nPID=')
    a = 'export PYTHONPATH="$PWD:$PWD/deps"'; assert s.count(a) == 1  # all cards of the machine, numbered as nvidia-smi does
    s = s.replace(a, 'export CUDA_DEVICE_ORDER=PCI_BUS_ID; [ -n "${GPUS:-}${CUDA_VISIBLE_DEVICES:-}" ] || export GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null | paste -sd, -)"\n' + a)
    s = s.replace('đặt trước lệnh: GPUS=0  WORKERS=6', 'đặt trước lệnh: GPUS=0,1,2,3 (mặc định: mọi card)  WORKERS=2 (số tiến trình mỗi card)')
    assert 'gop3' not in s.replace('../b200_gop3', ''); F['run_all.sh'], F['HUONG_DAN.md'] = s.encode(), (HERE / 'B200.md').read_bytes(); F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build():
    F, target = files(), HERE / f'{NAME}.tar.gz'
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    mark = dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])); (HERE / 'package.json').write_text(json.dumps(mark, indent=1)); print(target, target.stat().st_size, 'bytes', mark)


if __name__ == '__main__': build()

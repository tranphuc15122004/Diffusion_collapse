"""Builds b200_thu_tu.tar.gz from the four-card package that has already run: same launcher, same scheduler, same frozen code; only the job is new. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -m experiments.reach_dev.pool.next.orders.bundle"""
import gzip, hashlib, io, json, tarfile
from experiments.reach_dev.pool.next.backward.bundle import N, sha, stored
HERE, NAME, FROM = N / 'orders', 'b200_thu_tu_7', '7ef2bb21fcb9f1a856aa89130013341e338c3a7045f8a77ed8d7dedeafebf04e'


def files():
    raw = (N / 'backward/b200_xuoi_nguoc_4card.tar.gz').read_bytes(); assert sha(raw) == FROM, 'not the package that has run'
    with tarfile.open(fileobj=io.BytesIO(raw)) as t: F = {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t if m.isfile()}
    for n in list(F):
        if n.startswith(f'{N}/backward/') or n in ('left_llada.jsonl', 'left_dream.jsonl', 'SHA256SUMS', 'HUONG_DAN.md'): del F[n]
    for n in ('__init__', 'core', 'job', 'plan', 'b200_work', 'run', 'pack'): F[f'{HERE}/{n}.py'] = (HERE / f'{n}.py').read_bytes()
    F['short.json'] = json.dumps({m: sorted(i for h in 'AB' for i in stored(m, h)) for m in ('llada', 'dream')}).encode()
    s = F['run_all.sh'].decode(); s = s.replace('next.backward.', 'next.orders.').replace('ket_qua_xuoi_nguoc', 'ket_qua_thu_tu').replace('for d in ../b200_gop3 ', 'for d in ../b200_gop3 ../b200_thu_tu ../b200_xuoi_nguoc_4card '); assert 'backward' not in s and s.count('next.orders.') == 3
    def change(s, *pairs):
        for a, b in pairs: assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
        return s
    # MPS on a machine with several cards as well, never beside an MPS that somebody else has started. The daemon sees every card, so the numbers of the cards stay what they are; each worker still sees its own card only
    s = change(s, (''' && [ "$(nvidia-smi -L 2> /dev/null | grep -c '^GPU ')" = 1 ]''', ''), ('if timeout 60 nvidia-cuda-mps-control -d ', 'if timeout 60 env -u CUDA_VISIBLE_DEVICES nvidia-cuda-mps-control -d '), ('Only on a machine that shows one card and where nobody else runs MPS;', 'Only where nobody else runs MPS;'), ('WORKERS=2 (số tiến trình mỗi card)', 'WORKERS=7 (số tiến trình mỗi card)'))
    p = 'experiments/reach_dev/pool/lfcode/b200.py'; F[p] = change(F[p].decode(), ('if time.monotonic() > pause and sum(not w.ready for w in self.workers) < 3:', 'if time.monotonic() > pause and sum(not w.ready for w in self.workers) < 2 * len(slots):'), ('share[m] > 240', 'share[m] > 60')).encode()  # two workers a card may load at once; a worker is opened for less work
    F['run_all.sh'], F['HUONG_DAN.md'] = s.encode(), (HERE / 'B200.md').read_bytes(); F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build():
    F, target = files(), HERE / f'{NAME}.tar.gz'
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    mark = dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])); (HERE / 'package.json').write_text(json.dumps(mark, indent=1)); print(target, target.stat().st_size, 'bytes', mark)


if __name__ == '__main__': build()

"""Builds b200_prefix_t1.tar.gz from the files of b200_twig9: the same frozen code, the questions of two sets and 24 development questions, and the drafts of Prefix that exist. No accepted answer and no score.
From the project root: python -m experiments.reach_dev.pool.next.warm.bundle FOLDER_OF_ket_qua_doi_chung"""
import gzip, io, json, sys, tarfile
from pathlib import Path
from experiments.reach_dev.pool.next.backward.bundle import N, sha
from experiments.reach_dev.pool.next.unified import bundle as before
HERE, NAME, OUT, TWO = N / 'warm', 'b200_prefix_t1', 'ket_qua_prefix_t1', ('llada', 'dream')


def saved(folder):
    rows = []
    with gzip.open('experiments/reach_dev/pool/lfcode/night/b200/gop/cells_slim.jsonl.gz', 'rt', encoding='utf-8') as f, open(Path(folder) / 'cells.jsonl', encoding='utf-8') as g:
        for file, data in ((f, 'covtest'), (g, 'q')): rows += [dict(model=r['model'], data=data, seed=r['seed'], id=r['id'], texts=r['texts']) for r in map(json.loads, file) if r['data'] == data and r['arm'] == 'lead' and r['model'] in TWO]
    rows.sort(key=lambda r: (r['model'], r['data'], r['seed'], r['id'])); assert len(rows) == len({(r['model'], r['data'], r['seed'], r['id']) for r in rows}) == 2934
    return gzip.compress(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode(), mtime=0)


def files(folder):
    F = before.files()
    with tarfile.open(N / 'unified/b200_twig9.tar.gz') as t: old = {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t}
    assert F == old, 'the code is no longer that of b200_twig9'
    for x in ('SHA256SUMS', 'gold.json', 'stored.jsonl.gz', 'stored_long.json', 'have.jsonl.gz'): F.pop(x)
    for x in ('__init__', 'plan', 'pack', 'run'): F[str(N / f'control/{x}.py')] = (N / f'control/{x}.py').read_bytes()  # pack.rows and run.watch
    for x in ('__init__', 'plan', 'arms', 'b200_work', 'pack', 'run'): F[str(HERE / f'{x}.py')] = (HERE / f'{x}.py').read_bytes()
    Q = [json.loads(l) for l in F['questions.jsonl'].splitlines()]; F['questions.jsonl'] = ''.join(json.dumps({k: q[k] for k in ('set', 'id', 'question')}, ensure_ascii=False) + '\n' for q in Q if q['set'] in ('q', 'covtest', 'clock')).encode(); F['saved.jsonl.gz'] = saved(folder)
    s = F['run_all.sh'].decode().replace('next.unified.', 'next.warm.').replace('ket_qua_twig', OUT)
    def change(s, a, b): assert s.count(a) == 1, (s.count(a), a); return s.replace(a, b)
    s = change(s, 'for d in ../b200_cuoi ', 'for d in ../b200_doi_chung ../b200_cham ../b200_o_trong ../b200_twig9 ../b200_cuoi ')
    a = f'"$PY" -u -m experiments.reach_dev.pool.next.warm.run {OUT} "$@"; code=$?\n'
    s = change(s, a, f'''"$PY" -u -m experiments.reach_dev.pool.next.warm.run {OUT} grid; code=$?
if [ $code = 0 ] || [ $code = 4 ]; then  # 4: the trial has passed, some cells are missing
  if [ -n "${{MPS_DIR:-}}" ] && [ -d "$MPS_DIR" ]; then mps_off; trap 'rm -f $PID $HOST' EXIT; say "Đã tắt MPS để đo giờ."; sleep 5; fi  # our own MPS only; the trap must not stop another one later
  "$PY" -u -m experiments.reach_dev.pool.next.warm.run {OUT} clock; last=$?; [ $last = 0 ] || code=$last
fi
''')
    assert 'ket_qua_twig' not in s and 'next.unified' not in s; F['run_all.sh'], F['HUONG_DAN.md'], F['PREREG.md'] = s.encode(), (HERE / 'B200.md').read_bytes(), (HERE / 'PREREG.md').read_bytes()
    F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build(folder):
    F, target = files(folder), HERE / f'{NAME}.tar.gz'; assert not any('gold' in n or 'stored' in n for n in F)
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    (HERE / 'package.json').write_text(json.dumps(dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])), indent=1)); print(target, target.stat().st_size, 'bytes', len(F), 'files')


if __name__ == '__main__': build(sys.argv[1])

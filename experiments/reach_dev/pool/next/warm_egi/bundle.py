"""Builds b200_kiem_egi.tar.gz from the frozen files of b200_prefix_t1; only the drafts, the plan and the runner are new. No accepted answer and no score.
From the project root: python -m experiments.reach_dev.pool.next.warm_egi.bundle FOLDER_OF_ket_qua_twig"""
import gzip, io, json, sys, tarfile
from pathlib import Path
from experiments.reach_dev.pool.next.backward.bundle import N, sha
HERE, NAME, OUT, TWO = N / 'warm_egi', 'b200_kiem_egi', 'ket_qua_kiem_egi', ('llada', 'dream')


def saved(folder):
    rows = []
    with gzip.open('experiments/reach_dev/pool/lfcode/night/b200/gop/cells_slim.jsonl.gz', 'rt', encoding='utf-8') as f, open(Path(folder) / 'cells.jsonl', encoding='utf-8') as g:
        for file, data in ((f, 'covtest'), (g, 'q')): rows += [dict(model=r['model'], data=data, seed=r['seed'], id=r['id'], texts=r['texts']) for r in map(json.loads, file) if r['data'] == data and r['arm'] == 'egi_paper' and r['model'] in TWO]
    rows.sort(key=lambda r: (r['model'], r['data'], r['seed'], r['id'])); assert len(rows) == len({(r['model'], r['data'], r['seed'], r['id']) for r in rows}) == 2934
    return gzip.compress(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode(), mtime=0)


def files(folder):
    first = N / 'warm/b200_prefix_t1.tar.gz'; assert sha(first.read_bytes()) == json.loads((N / 'warm/package.json').read_text())['archive']
    with tarfile.open(first) as t: F = {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t}
    assert F[str(N / 'warm/arms.py')] == (N / 'warm/arms.py').read_bytes(), 'the check is no longer that of b200_prefix_t1'; F.pop('SHA256SUMS')
    for x in ('plan', 'b200_work', 'pack', 'run'): F.pop(str(N / f'warm/{x}.py'))
    for x in ('__init__', 'plan', 'b200_work', 'pack', 'run'): F[str(HERE / f'{x}.py')] = (HERE / f'{x}.py').read_bytes()
    F['questions.jsonl'] = b''.join(l + b'\n' for l in F['questions.jsonl'].splitlines() if json.loads(l)['set'] != 'clock'); F['saved.jsonl.gz'] = saved(folder); s = F['run_all.sh'].decode()
    a = s.index('"$PY" -u -m experiments.reach_dev.pool.next.warm.run'); b = s.index('[ $code = 0 ] && say "=== Kết thúc"'); s = s[:a] + f'"$PY" -u -m experiments.reach_dev.pool.next.warm_egi.run {OUT}; code=$?\n' + s[b:]
    s = s.replace('next.warm.', 'next.warm_egi.').replace('ket_qua_prefix_t1', OUT); assert s.count('for d in ../b200_doi_chung ') == 1 and s.count('warm_egi.') == 3; F['run_all.sh'] = s.replace('for d in ../b200_doi_chung ', 'for d in ../b200_prefix_t1 ../b200_doi_chung ').encode()
    F['HUONG_DAN.md'], F['PREREG.md'] = (HERE / 'B200.md').read_bytes(), (HERE / 'PREREG.md').read_bytes(); F['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(F.items())).encode(); return F


def build(folder):
    F, target = files(folder), HERE / f'{NAME}.tar.gz'; assert not any('gold' in n or 'stored' in n for n in F)
    with target.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(F.items()): i = tarfile.TarInfo(f'{NAME}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    (HERE / 'package.json').write_text(json.dumps(dict(archive=sha(target.read_bytes()), manifest=sha(F['SHA256SUMS'])), indent=1)); print(target, target.stat().st_size, 'bytes', len(F), 'files')


if __name__ == '__main__': build(sys.argv[1])

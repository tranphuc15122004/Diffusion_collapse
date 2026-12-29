"""Packs what is left of PREREG_CONFIRM.md into one archive that needs nothing of the earlier runs: the archive of the main run on the B200 with the partner's newer adapters.py and the files of this folder on top. The questions that only finished levels use stay out.
usage: python experiments/reach_dev/pool/confirm/build.py [old]        (from the project folder; `old` first writes old_cells.jsonl.gz from the merged cells of the main run, which are only on this machine)"""
import gzip, hashlib, io, itertools, json, sys, tarfile
from pathlib import Path

POOL = Path('experiments/reach_dev/pool')
HERE, OLD, NEW = POOL / 'confirm', POOL / 'b200/openfirst_b200.tar.gz', 'openfirst_chay_not'
GONE = ('/popqa_stratified.jsonl', '/newq2.jsonl', '/newopen.jsonl', '/parts.jsonl', '/short_answer_suite.jsonl')  # sets of the finished levels M3, B2a, B2c, M5, and one that only the main run used
START = {'experiments.reach_dev.pool.lfcode.b200 ket_qua': 'experiments.reach_dev.pool.confirm.run ket_qua_chay_not', 'ket_qua/workers.log': 'ket_qua_chay_not/workers.log', 'b200.log': 'xac_nhan.log', 'PREREG_B200.md': 'PREREG_CONFIRM.md'}
ADD = [Path('src/official_baselines/adapters.py'), POOL / 'position/arms.py', POOL / 'position/plan.py']


def old_cells():
    sys.path.insert(0, '.')
    from experiments.reach_dev.pool.confirm.plan import COV, INF
    from experiments.reach_dev.pool.m3lf.open_text import score
    G, n = POOL / 'lfcode/night/b200/gop', 0
    S = json.loads((G / 'sims.json').read_text())
    LATER = Path('experiments/reach_dev/colab_runs/vi_tri_20261227/ket_qua_vi_tri/cells_slim.jsonl.gz')  # egi_check ran after the main run
    with gzip.open(G / 'cells_slim.jsonl.gz', 'rt') as f, gzip.open(LATER, 'rt') as later, open(HERE / 'old_cells.jsonl.gz', 'wb') as raw, gzip.GzipFile('', 'wb', fileobj=raw, mtime=0) as out:
        for r in map(json.loads, itertools.chain(f, later)):
            if r['model'] not in ('llada', 'dream') or r['prompt_mode'] != 'chat_template':
                continue
            row = {k: r[k] for k in ('model', 'data', 'arm', 'seed', 'id')}
            if r['data'] == COV and r['seed'] in (404, 505, 606) and r['arm'] in ('openfirst', 'det_post', 'egi_paper', 'daedal', 'tct', 'tlc_off32', 'eoser', 'taps') or r['data'] == COV and r['seed'] in (404, 505) and r['arm'] in ('lead', 'hot0', 'opendet', 'nocheck', 'when1', 'when32', 'egi_check'):
                row.update(groups=r['groups'], gold_count=r['gold_count'])
            elif r['data'] == INF and r['seed'] in (404, 505) and r['arm'] in ('openfirst', 'tlc_off32'):
                v = score(r['texts'], S['|'.join(str(row[k]) for k in ('model', 'data', 'arm', 'seed', 'id'))])
                row['v'] = {k: float(v[k]) for k in ('svp', 'distinct', 'both_valid', 'distance', 'rep4')}
            else:
                continue
            out.write((json.dumps(row) + '\n').encode())
            n += 1
    print(n, 'old cells')


if sys.argv[1:] == ['old']:
    old_cells()
with tarfile.open(OLD) as t:
    content = {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t if m.isfile()}
start = content['run_all.sh'].decode()
for a, b in START.items():
    if a not in start:
        raise SystemExit(f'run_all.sh has changed: {a}')
    start = start.replace(a, b)
at = '"$PY" -u -m experiments.reach_dev.pool.confirm.run'
if start.count(at) != 1:
    raise SystemExit('run_all.sh has changed: the line that starts the program')
content['run_all.sh'] = start.replace(at, (HERE / 'mps.sh').read_text() + at).encode()
content['HUONG_DAN.md'] = (HERE / 'HUONG_DAN.md').read_bytes()
for p in (*(p for p in HERE.glob('*.py') if p.name not in ('build.py', 'questions.py')), HERE / 'PREREG_CONFIRM.md', HERE / 'old_cells.jsonl.gz', *ADD):
    content[str(p)] = p.read_bytes()
content = {n: b for n, b in content.items() if not n.endswith(GONE) and n != 'SHA256SUMS'}
content['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in sorted(content.items())).encode()
out = HERE / f'{NEW}.tar.gz'
with open(out, 'wb') as raw, gzip.GzipFile('', 'wb', fileobj=raw, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
    for n, b in sorted(content.items()):
        i = tarfile.TarInfo(f'{NEW}/{n}')
        i.size, i.mode, i.mtime = len(b), 0o755 if n.endswith('.sh') else 0o644, 1766900000
        t.addfile(i, io.BytesIO(b))
print(len(content), 'files,', round(out.stat().st_size / 1e6, 2), 'MB; home paths in:', [n for n, b in content.items() if b'/Users/' in b] or 'none')

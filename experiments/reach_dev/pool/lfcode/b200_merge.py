"""Joins the test cells of the A30 (seeds 404 and 505, the locked run) with the cells that came back from the B200, so that the main table has five seeds. A cell that both have is taken from the A30.
usage: python -m experiments.reach_dev.pool.lfcode.b200_merge night_folder b200_folder out_folder        b200_folder: the unpacked ket_qua_b200.tar.gz; the tables are written to out_folder/BANG_B200.md"""
import gzip, json, shutil, sys
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200_report as report, paper_tables
from experiments.reach_dev.pool.lfcode.b200_plan import TEN

ARMS = {*TEN.split(), 'beta0', 'nocheck', 'lead', 'opendet'}


def a30(folder):
    """cells and similarities of the A30 run in the format of the B200 report"""
    folder, S, rows, sims = Path(folder), {}, [], {}
    for f in ('night_sims.json', 'final_sims.json', 'first_sims.json'):
        if (folder / f).exists():
            S.update(json.loads((folder / f).read_text()))
    tables = {(t['model'], t['data'], t['arm'], t['id']): {k: t[k] for k in ('tokens', 'p', 'odds', 'w', 'said')} for t in report.read(folder / 'first_tables.jsonl.gz')}
    for r in paper_tables.fr.everything(folder):  # the locked reader; paper_tables puts the cells of run_first.py first
        if r['data'] in ('covtest', 'inftest') and r['seed'] in (404, 505) and r['arm'] in ARMS:
            old = f"{r.get('folder')}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}"
            if r['arm'] == 'openfirst' and (r['model'], r['data'], r['arm'], r['id']) in tables:
                r = dict(r, options=tables[r['model'], r['data'], r['arm'], r['id']])
            if r['data'] == 'inftest':
                if old not in S:
                    continue
                sims[report.key(r)] = S[old]
            rows.append(r)
    return rows, sims


def main(night, b200, out):
    b200, out = Path(b200), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, sims = a30(night)
    have = {report.key(r) for r in rows}
    more = [r for r in report.read(b200 / 'cells_slim.jsonl.gz') if report.key(r) not in have]
    print(len(rows), 'ô của A30,', len(more), 'ô của B200')
    with gzip.open(out / 'cells_slim.jsonl.gz', 'wt') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows + more)
    (out / 'sims.json').write_text(json.dumps({**json.loads((b200 / 'sims.json').read_text()), **sims}))
    for n in ('timing.jsonl', 'check.jsonl', 'failed.json', 'models.json'):
        if (b200 / n).exists():
            shutil.copy(b200 / n, out / n)
    report.main(out)


if __name__ == '__main__':
    main(*sys.argv[1:])

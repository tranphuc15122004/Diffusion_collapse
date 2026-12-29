"""Counts what has been computed and puts everything into one file, also when the run is not finished. Nothing is scored here: the reference answers are not on this machine.
usage: python -m experiments.reach_dev.pool.next.b200.pack ket_qua_moi"""
import collections, json, sys, tarfile, statistics
from pathlib import Path
from . import order


def rows(path):
    if path.exists():
        with path.open('rb') as f:
            for line in f:
                if line.endswith(b'\n'): yield json.loads(line)  # the last line may have been cut when the run was stopped


def main(out='ket_qua_moi'):
    out = Path(out); have, spent = set(), collections.defaultdict(list)
    for r in rows(out / 'cells.jsonl'):
        have.add((r['model'], r['data'], r['arm'], r['seed'], r['id']))
        if 'seconds' in r: spent[r['model'], r['data'], r['arm']].append(r['seconds'])
        if 'scout_seconds' in r:
            spent[r['model'], r['data'], 'SCOUT'].append(r['scout_seconds'])
        if 'n1' in r and r['a1']['short']:  # eight drafts of one short question, measured one after the other in the same worker
            for name, x in (('SCOUT', r['s1']), ('bản ghép', r['n1']['light']), ('bản ghép, chấm một lượt', r['n1']['fast'])): spent[r['model'], r['data'], name].append(x['seconds'])
    want = {c for b, _ in order.BLOCKS for c in order.cells(b)}; missing = collections.Counter(f'{c[1]} {c[0]}' for c in want - have); state = dict(complete=not missing, have=len(have & want), need=len(want), missing=dict(missing))
    state.update(mode=order.MODE, stage=order.STAGE['what'], total_saved=len(have), generated=not missing)
    if order.STAGE['what'] == 'test':
        state['complete'] = not missing and (order.MODE != 'full' or (out / 'sims.json').exists())
        state['embeddings'] = (out / 'sims.json').exists()
    if order.STAGE['what'] == 'test':
        state['full_complete'] = state['complete'] and order.MODE == 'full'
    text = ['# Tiến độ - ' + order.MODE, '', f"{state['have']}/{state['need']} ô. Máy này không có đáp án nên chưa có điểm; điểm được chấm sau khi gửi tệp về.", '', '| Mô hình | Tập | Nhánh | Ô | Giây mỗi ô, trung vị |', '|---|---|---|---:|---:|']
    text += [f'| {m} | {d} | {a} | {len(v)} | {statistics.median(v):.2f} |' for (m, d, a), v in sorted(spent.items()) if not isinstance(v[0], list)]
    (out / 'BANG.md').write_text('\n'.join(text) + '\n', encoding='utf-8'); (out / 'status.json').write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding='utf-8')
    there = [out / n for n in ('cells.jsonl', 'BANG.md', 'status.json', 'sims.json', 'models.json', 'failed.json', 'workers.log', 'package.sha256') if (out / n).exists()] + [p for p in (Path('SHA256SUMS'), Path('scout.log')) if p.exists()]
    target = out / f'{out.name}.tar.gz'
    with tarfile.open(out / 'pack.tmp', 'w:gz', compresslevel=4) as t:
        for p in there: t.add(p, arcname=f'{out.name}/{p.name}')
    (out / 'pack.tmp').replace(target); print(f"Đã gói {state['have']}/{state['need']} ô vào {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True); print('\n'.join(x for x in text[4:] if 'SCOUT' in x or 'bản ghép' in x), flush=True); return state


if __name__ == '__main__': main(*sys.argv[1:2])

"""The only program of the package that opens the accepted answers (gold.json). It runs after the last cell is finished and writes KET_QUA.md and summary.json. usage: python -m experiments.reach_dev.pool.next.unified.score ket_qua_twig

Every method is scored from the drafts it wrote, seeds averaged first."""
import collections, json, math, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next.final import score as S
from experiments.reach_dev.pool.next.unified import pack, plan
S.SETS = [(k, t.replace('chưa ai mở', 'bản trước đã mở một lần')) for k, t in S.SETS]
TWO, MODELS, SETS, say, ci = S.TWO, S.MODELS, S.SETS, S.say, S.ci
S.NAMES.update(twig='TWIG', no_tree='lấy mẫu thay cho cây', tree_sure='cây theo thứ tự thường của dLLM', tree_step='cây, mỗi lần đọc một token', tree_n90='cây, nucleus 0,90', tree_n99='cây, nucleus 0,99', only_p='chỉ p, không tự kiểm', only_odds='chỉ odds, không p', rows64='cây 64 hàng', rows32='cây 32 hàng')


class Data(S.Data):
    def __init__(self, folder, home='.'):
        super().__init__(folder, home); self.shares = collections.defaultdict(list)
        for r in pack.rows(Path(folder) / 'cells.jsonl'):
            if 'drafts' not in r: continue
            s, m, a, i = (r[k] for k in ('data', 'model', 'arm', 'id')); self.shares[s, m, a].append((r['ended'], r['cost']['tree'], r['cost']['all'], *(np.mean([v[k] for v in r['reads'].values()]) for k in ('rows', 'read'))))
            if s != 'inftest': self.drafts[s, m, a, i].update({int(k): [self.gold(s, i, t) for t in v] for k, v in r['drafts'].items()})


def rules(R, s, first):
    G = {b: R.gap(s, 'twig', b) for b in ('det_post', 'egi_paper', 'egi_check', 'openfirst')}; more = lambda g: g['answers'][1] > 0 and min(x['answers'] for x in g['by_model'].values()) > 0
    R.rule(f'{first}1. {s}: nhiều đáp án đúng khác nhau hơn Det, EGI, EGI + phép kiểm, SCOUT', all(map(more, G.values())) if all(G.values()) else None, '; '.join(f"{S.NAMES[b]} {say(g['answers'], 3)}" for b, g in G.items() if g)); d = G['det_post']
    R.rule(f'{first}2. {s}: Acc trung bình không thấp hơn Det ở từng mô hình', min(x['acc'] for x in d['by_model'].values()) >= 0 if d else None, ' | '.join(f"{MODELS[m]} {x['acc']:+.2f}" for m, x in d['by_model'].items()) if d else '')
    R.rule(f'{first}3. {s}: nhiều đáp án hơn Det khi cùng số bản nháp đúng', d['same'][1] > 0 if d else None, (f"Det {say(d['same'], 3)}" if d else '') + (f"; so với EGI (chỉ báo cáo) {say(G['egi_paper']['same'], 3)}" if G['egi_paper'] else ''))


LONG = ('svp', 'both_valid', 'distance', 'distinct', 'rep4', 'words')
def long(R, folder, home):
    """Infinity-Chat. The other methods were scored before by the same function; their numbers for each prompt travel in stored_long.json"""
    from experiments.reach_dev.pool.m3lf.open_text import score
    V = {m: {a: {i: np.array([x[k] if x[k] is not None else np.nan for k in LONG], float) for i, x in d.items()} for a, d in v.items()} for m, v in json.loads((Path(home) / 'stored_long.json').read_text()).items()}; sims = {r['key']: r['sim'] for r in pack.rows(folder / 'long_sims.jsonl')}; mine = collections.defaultdict(list)
    for r in pack.rows(folder / 'cells.jsonl'):
        if r['data'] == 'inftest' and r['arm'] == 'twig':
            for s, t in r['drafts'].items():
                k = '|'.join((r['model'], 'twig', s, r['id']))
                if k in sims: x = score(t, sims[k]); mine[r['model'], r['id']].append([x[n] for n in LONG])
    for (m, i), x in mine.items(): V[m].setdefault('twig', {})[i] = np.array([np.nanmean(c) if not np.isnan(c).all() else np.nan for c in np.array(x, float).T])
    if not all('twig' in V[m] for m in TWO): return R.add('Câu dài chưa có độ giống nhau (thiếu BGE-M3), chưa chấm.')
    arms = ['twig', *(a for a in ('openfirst', 'egi_paper', 'det_post', 'daedal', 'tlc_off32', 'tct', 'eoser', 'taps', 'srd') if all(a in V[m] for m in TWO))]; ids = sorted(set.intersection(*(set(V[m][a]) for m in TWO for a in arms))); X = {a: np.array([[V[m][a][i] for i in ids] for m in TWO]) for a in arms}
    R.table([f'{len(ids)} câu (LLaDA / Dream)', 'SVP', 'Cặp dùng được', 'Khoảng cách của cặp dùng được', 'Cụm khác nhau', 'Lặp 4-gram', 'Số từ'], [[S.NAMES.get(a, a), *(' / '.join(f'{np.nanmean(X[a][j, :, k]):.{0 if n == "words" else 3}f}' for j in range(2)) for k, n in enumerate(LONG))] for a in arms])
    G = {a: [ci((X['twig'] - X[a])[..., k].mean(0)) for k in (0, 1)] for a in arms[1:]}; R.out['long'] = dict(prompts=len(ids), means={a: np.nanmean(X[a], 1).tolist() for a in arms}, gaps=G); R.table(['TWIG trừ', 'SVP', 'Cặp dùng được'], [[S.NAMES.get(a, a), say(g[0], 3), say(g[1], 3)] for a, g in G.items()])
    one = lambda a, k: (X['twig'] - X[a])[..., k].mean(1)
    R.rule('5a. Câu dài: SVP cao hơn EGI ở cả hai mô hình', bool((one('egi_paper', 0) > 0).all()), say(G['egi_paper'][0], 3)); R.rule('5b. Câu dài: SVP trung bình không thấp hơn SCOUT', G['openfirst'][0][0] >= 0, say(G['openfirst'][0], 3)); R.rule('5c. Câu dài: tỉ lệ cặp dùng được không thấp hơn SCOUT quá 0,03', G['openfirst'][1][0] >= -.03, say(G['openfirst'][1], 3))


def main(folder, home='.'):
    D = Data(folder, home); R = S.Report(D); folder = Path(folder); status = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else {}; arms = 'twig openfirst egi_check egi_paper det_post daedal tlc_off32 tct eoser taps srd lead'.split(); base = ['openfirst', 'egi_check', 'egi_paper', 'det_post']
    R.add('# Kết quả TWIG thống nhất', '', f"Quy tắc ghi trước trong PREREG.md. Đã có {status.get('have', '?')}/{status.get('need', '?')} ô. Khoảng trong ngoặc vuông: bootstrap 95% theo câu hỏi, trung bình LLaDA và Dream.", '')
    if status.get('missing'): R.add(f"Thiếu: {status['missing']}", '')
    R.add('## 1. Tiêu chí đã khóa', ''); rules(R, 'q', ''); rules(R, 'covtest', '4.'); R.add('', '## 2. Câu dài (Infinity-Chat)'); long(R, folder, home); R.add('', '## 3. Thời điểm viết ô rẽ nhánh'); S.times(R); R.add('', '## 4. Từng tập câu hỏi')
    for s, title in SETS: R.add('', f'### {title}'); R.means(s, s, arms); R.gaps(s, 'twig', base)
    R.add('', '## 5. Bỏ từng phần, và cách khác để có đáp án'); more = ['only_p', 'only_odds', 'rows64', 'rows32', 'no_tree', 'tree_sure', 'tree_step', 'tree_n90', 'tree_n99', 'lists', 'direct']; names = {'lists': 'xin danh sách 5 đáp án', 'direct': 'rút thẳng đáp án của SCOUT'}
    for s in ('q', 'covtest'): R.add('', f'### {dict(SETS)[s]}'); R.means(s + ', variants', s, ['twig', *more], names=names); R.gaps(s, 'twig', more, names=names)
    R.add('', '## 6. Mô hình khác', '', 'Cùng cây, cùng phép kiểm, cùng công thức. Sau nhánh dở, bộ viết thường dùng của từng mô hình viết tiếp.')
    for s in ('covtest', 'q'):
        for m in list(MODELS)[2:]:
            if D.all(s, m, 'twig'): R.add('', f'### {MODELS[m]}, {dict(SETS)[s]}'); others = ['openfirst', 'egi_paper', 'det_post', 'ord20', 'ar06', 'ar10']; R.means(f'{s}, {m}', s, ['twig', *others], (m,)); R.gaps(s, 'twig', others, (m,))
    R.add('', '## 7. Chia nhỏ CoverageQA'); g = D.gold.g['covtest']
    for t, f in (('giống câu dev', lambda x: x['near']), ('không giống câu dev', lambda x: not x['near']), ('không phải câu về quốc gia', lambda x: x['category'] != 'country')): ids = [i for i in D.ids['covtest'] if f(g[i])]; R.add('', f'### {len(ids)} câu {t}'); R.means('covtest, ' + t, 'covtest', ['twig', *base], ids=ids); R.gaps('covtest', 'twig', base, ids=ids, tag=', ' + t)
    R.add('', '## 8. Số bản nháp K'); ks, rows = (1, 2, 4, 8), []
    for s in ('q', 'covtest'):
        for a in ['twig', *base]:
            C = [D.all(s, m, a) for m in TWO]
            if all(C): rows.append([f'{s}, {S.NAMES[a]}', *(' / '.join(f'{np.mean([c.at(k) for c in x.values()]):.3f}' for x in C) for k in ks)])
    if rows: R.table(['Số đáp án đúng khác nhau (LLaDA / Dream)', *(f'K = {k}' for k in ks)], rows)
    R.add('', '## 9. Chi phí của TWIG'); R.out['cost'] = {}; rows = []
    for (s, m, a), v in D.shares.items():
        if a == 'twig' and m in (*TWO, *plan.BASE): x = np.mean(v, 0); R.out['cost'][f'{s} {m}'] = x.tolist(); rows.append([f'{s}, {MODELS[m]}', f'{x[0]:.3f}', f'{x[1]:.0f}', f'{x[2] - x[1]:.0f}', f'{x[4]:.0f} / {x[3]:.0f}', f'{x[2] + x[4]:.0f}', 512 if s == 'inftest' else 256])
    if rows: R.table(['Tập, mô hình', 'Xác suất bốc đáp án đã xong', 'Dòng đọc cho cây', 'Dòng đọc để tự kiểm', 'Dòng đọc để viết tiếp: cần / nếu không bỏ gì', 'Tổng dòng TWIG đọc', 'Det, EGI'], rows)
    clock, read = collections.defaultdict(list), collections.defaultdict(list)
    for r in pack.rows(folder / 'timing.jsonl'):
        k, c = (r['data'], r['model'], r['arm']), r.get('cost') or {}; clock[k].append(r['seconds']); n = c['all'] + sum(v['read'] for v in r['reads'].values()) if 'reads' in r else c.get('sequences')
        if n is not None: read[k].append(n)
    for d, title in (('clock', 'câu ngắn'), ('clocklong', 'câu dài')):
        rows = [[S.NAMES[a], *(f"{np.median(clock[d, m, a]):.2f} / {np.mean(read[d, m, a]) if read[d, m, a] else math.nan:.0f}" for m in TWO)] for a in ('twig', *plan.RIVALS.split(), 'egi_check') if all(clock.get((d, m, a)) for m in TWO)]
        if rows: R.table([f"{len(plan.questions()[d])} {title} dev: giây (trung vị) cho tám bản nháp / số dòng đọc trung bình; một tiến trình một card, cùng một lượt", *(MODELS[m] for m in TWO)], rows)
    R.out['seconds'] = {' '.join(k): float(np.median(v)) for k, v in clock.items()}; R.out['read'] = {' '.join(k): float(np.mean(v)) for k, v in read.items() if v}
    (folder / 'KET_QUA.md').write_text('\n'.join(R.text) + '\n', encoding='utf-8'); (folder / 'summary.json').write_text(json.dumps(R.out, ensure_ascii=False, indent=1), encoding='utf-8'); print('\n'.join(l for l in R.text if l.startswith('- **')), flush=True); return R


if __name__ == '__main__': main(*sys.argv[1:3])

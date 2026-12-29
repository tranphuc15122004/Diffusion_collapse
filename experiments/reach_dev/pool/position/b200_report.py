"""Tables of PREREG_POSITION.md. Units are questions; every arm is first averaged over its seeds inside a question; intervals: 20,000 bootstrap samples of questions.
usage: python -m experiments.reach_dev.pool.position.b200_report out [cells_slim.jsonl.gz of the main run]
The second file is needed only for the comparison with arms that already ran. Writes out/BANG_VI_TRI.md, out/cells_slim.jsonl.gz and out/ket_qua_vi_tri.tar.gz"""
import collections, gzip, json, sys, tarfile
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.position.plan import COV, FORTY, LEVELS

NAME = {'llada': 'LLaDA-8B-Instruct', 'dream': 'Dream-v0-Instruct-7B'}
ARM = {'lead': 'thứ tự trái sang phải, T=0,6', 'hot0': 'làm phẳng token 1', 'hot1': 'làm phẳng token 2', 'hot2': 'làm phẳng token 3', 'hot3': 'làm phẳng token 4', 'openfirst': 'OpenFirst', 'det_post': 'Det', 'egi_paper': 'EGI',
       'egi_check': 'EGI + tự chấm', 'opendet': 'token đầu của OpenFirst, phần sau theo Det', 'when1': 'token đầu ở bước 1', 'when24': 'bước 24', 'when28': 'bước 28', 'when30': 'bước 30', 'when31': 'bước 31', 'when32': 'bước 32'}
rng = np.random.default_rng(0)


def read(path):
    out = []
    with (gzip.open if str(path).endswith('.gz') else open)(path, 'rt') as f:
        for l in f:
            try:
                out.append(json.loads(l))
            except ValueError:
                pass  # a line that is being written right now
    return out


vn = lambda s: s.replace('.', ',').replace('-', '−')
ci = lambda v: vn('{:+.2f} [{:.2f}; {:.2f}]'.format(np.mean(v), *np.percentile(np.asarray(v)[rng.integers(0, len(v), (20000, len(v)))].mean(1), [2.5, 97.5]))) if len(v) > 1 else '–'
place = lambda pairs: min(((-n, int(k)) for k, n in pairs.items()), default=(0, 1))[1]


class Cells:
    def __init__(self, rows):
        self.at = {(r['data'], r['model'], r['arm'], r['seed'], r['id']): r for r in rows}
        self.item = {(r['model'], r['id']): r for r in rows if 'parting' in r}

    def seeds(self, data, model, arm):
        return sorted({k[3] for k in self.at if k[:3] == (data, model, arm)})

    def of(self, data, model, arm, what, ids, seeds=None):
        """one number for each question, the mean over the seeds; None if a cell is missing"""
        f = {'acc': lambda r: 100 * np.mean([g is not None for g in r['groups']]), 'ans': lambda r: len({g for g in r['groups'] if g is not None}), 'recall': lambda r: 100 * len({g for g in r['groups'] if g is not None}) / r['gold_count']}[what]
        seeds = seeds or self.seeds(data, model, arm)
        try:
            return np.array([np.mean([f(self.at[data, model, arm, s, i]) for s in seeds]) for i in ids]) if seeds else None
        except KeyError:
            return None


def tables(c, models=('llada', 'dream')):
    out = ['# Kết quả thí nghiệm vị trí', '', 'Đăng ký trước ở `PREREG_POSITION.md`. #Ans: số đáp án đúng khác nhau trong 8 bản nháp. Trong ngoặc vuông: khoảng tin cậy 95%, lấy mẫu lại theo câu.']
    for m in models:
        forty = sorted({k[4] for k in c.at if k[:2] == (FORTY, m)})
        if not forty:
            continue
        k = {i: place(c.item[m, i]['parting']) for i in forty}
        out += ['', f'## {NAME[m]}: 40 câu', '', 'Chỗ tách của đáp án (token thứ mấy: số câu): ' + ', '.join(f'{a}: {n}' for a, n in sorted(collections.Counter(k.values()).items()))]
        for title, ids in (('Đáp án tách nhau ngay ở token 1', [i for i in forty if k[i] == 1]), ('Đáp án tách nhau ở token 2 trở đi', [i for i in forty if k[i] > 1])):
            out += ['', f'**{title}** ({len(ids)} câu)', '', '| Bản | Acc | #Ans | #Ans hơn thứ tự trái sang phải |', '|---|---:|---:|---:|']
            base = c.of(FORTY, m, 'lead', 'ans', ids)
            for a in LEVELS[0][1][0][2].split():
                v = c.of(FORTY, m, a, 'ans', ids)
                if v is not None and len(ids):
                    out.append('| ' + ' | '.join((ARM[a], vn('%.1f' % c.of(FORTY, m, a, 'acc', ids).mean()), vn('%.2f' % v.mean()), '' if a == 'lead' or base is None else ci(v - base))) + ' |')
        late = [i for i in forty if 1 < k[i] <= 4]
        if late and c.of(FORTY, m, 'hot3', 'ans', forty) is not None and c.of(FORTY, m, 'lead', 'ans', forty) is not None:
            one = lambda a, i: c.of(FORTY, m, a, 'ans', [i])[0]
            here, first = np.array([one(f'hot{k[i] - 1}', i) - one('lead', i) for i in late]), np.array([one('hot0', i) - one('lead', i) for i in late])
            early = [i for i in forty if k[i] == 1]
            first1, rest1 = np.array([one('hot0', i) - one('lead', i) for i in early]), np.array([np.mean([one(f'hot{j}', i) for j in (1, 2, 3)]) - one('lead', i) for i in early])
            out += ['', f'So sánh chính, #Ans. {len(late)} câu tách ở token 2 đến 4: làm phẳng đúng chỗ tách {ci(here)}, làm phẳng token 1 {ci(first)}, hiệu **{ci(here - first)}**. '
                        f'{len(early)} câu tách ở token 1: làm phẳng token 1 {ci(first1)}, trung bình làm phẳng token 2 đến 4 {ci(rest1)}, hiệu **{ci(first1 - rest1)}**.']
    for m in models:
        ids = sorted({k[4] for k in c.at if k[:2] == (COV, m)})
        if not ids:
            continue
        pairs = [p for i in ids if (m, i) in c.item and (p := c.item[m, i]['parting'])]  # a question with a single accepted answer has no pair
        out += ['', f'## {NAME[m]}: 95 câu test']
        if pairs:
            share = np.mean([[sum(n for q, n in p.items() if lo <= int(q) <= hi) / sum(p.values()) for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 999))] for p in pairs], 0)
            out += ['', 'Tỉ lệ cặp đáp án đúng tách nhau ở token 1, 2, 3, từ 4 trở đi (' + str(len(pairs)) + ' câu có từ hai đáp án): ' + ', '.join(vn(f'{100 * x:.1f}%') for x in share)]
        rows = [r for r in c.at.values() if (r['data'], r['model'], r['arm']) == (COV, m, 'egi_check')]
        if rows:
            at = collections.Counter(r['place'] for r in rows)
            out += ['', 'EGI chọn ô (thứ mấy: tỉ lệ câu): ' + ', '.join(f"{p}: {vn(f'{100 * n / len(rows):.0f}%')}" for p, n in at.most_common(8))]
        out += ['', '| Bản | Seed | Acc | Recall@8 | #Ans |', '|---|---:|---:|---:|---:|']
        for a in ('det_post', 'egi_paper', 'egi_check', 'opendet', 'openfirst', 'when1', 'when24', 'when28', 'when30', 'when31', 'when32'):
            v = [c.of(COV, m, a, w, ids) for w in ('acc', 'recall', 'ans')]
            if v[0] is not None:
                out.append(f"| {ARM[a]} | {len(c.seeds(COV, m, a))} | " + ' | '.join(vn(f'{x.mean():.{d}f}') for x, d in zip(v, (2, 2, 2))) + ' |')
        lines = []
        for a, b in (('egi_check', 'egi_paper'), ('egi_check', 'opendet'), ('egi_check', 'openfirst'), ('when28', 'when24'), ('when30', 'when24'), ('when31', 'when24'), ('when31', 'when32')):
            s = sorted(set(c.seeds(COV, m, a)) & set(c.seeds(COV, m, b)))
            x, y = ([c.of(COV, m, z, w, ids, s) for w in ('acc', 'recall', 'ans')] if s else [None] * 3 for z in (a, b))
            if x[0] is not None and y[0] is not None:
                lines.append(f'| {ARM[a]} trừ {ARM[b]} | {len(s)} | ' + ' | '.join(ci(p - q) for p, q in zip(x, y)) + ' |')
        if lines:
            out += ['', '| Hiệu | Seed chung | Acc | Recall@8 | #Ans |', '|---|---:|---:|---:|---:|', *lines]
    return '\n'.join(out) + '\n'


def main(out, *old):
    out = Path(out)
    new = read(out / 'cells.jsonl')
    have = {(r['data'], r['model'], r['arm'], r['seed'], r['id']) for r in new}
    more = [r for f in old for r in read(f) if r['data'] == COV and r['model'] in NAME and (r['data'], r['model'], r['arm'], r['seed'], r['id']) not in have]
    text = tables(Cells(more + new))
    (out / 'BANG_VI_TRI.md').write_text(text)
    with gzip.open(out / 'cells_slim.jsonl.gz', 'wt') as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with tarfile.open(out / 'ket_qua_vi_tri.tar.gz', 'w:gz') as t:
        for n in ('cells_slim.jsonl.gz', 'BANG_VI_TRI.md', 'check.jsonl', 'failed.json'):
            if (out / n).exists():
                t.add(out / n, arcname=n)
    print(text)


if __name__ == '__main__':
    main(*sys.argv[1:])

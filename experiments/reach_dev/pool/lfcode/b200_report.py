"""Scores and tables of PREREG_B200.md. Units are questions or prompts; every arm is first averaged over its seeds inside a unit; intervals: 20,000 bootstrap samples of units.
usage: python -m experiments.reach_dev.pool.lfcode.b200_report out [folder ...]       out: folder of b200.py; other folders: more cells (cells_slim.jsonl.gz, sims.json) to be read together with them
writes out/BANG_B200.md, out/bang_b200.json, out/cells_slim.jsonl.gz, out/sims.json and the archive out/ket_qua_b200.tar.gz"""
import collections, gzip, json, sys, tarfile, time
from math import comb
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import b200_plan as plan
from experiments.reach_dev.pool.lfcode.final_report import ci, closed, diff, mean
from experiments.reach_dev.pool.lfcode.night_tables import CLOSED, interval, units
from experiments.reach_dev.pool.m3lf.analyze import equal, hit
from experiments.reach_dev.pool.m3lf.open_text import score

MODEL = {'llada': 'LLaDA-8B-Instruct', 'dream': 'Dream-v0-Instruct-7B', 'dream_base': 'Dream-v0-Base-7B', 'llada_base': 'LLaDA-8B-Base', 'qwen': 'Qwen2.5-7B-Instruct', 'qwen_base': 'Qwen2.5-7B', 'llama': 'Llama-3.1-8B-Instruct', 'llama_base': 'Llama-3.1-8B'}
NAME = {'openfirst': 'OpenFirst', 'det_post': 'Det', 'egi_paper': 'EGI', 'tlc_off32': 'TLC', 'tct': 'TCT', 'taps': 'TAPS', 'eoser': 'EOSER', 'srd': 'SRD', 'daedal': 'DAEDAL', 'm3': 'M3', 'lfstart2': 'LFstart2',
        'beta0': 'không tự chấm (`beta0`)', 'nocheck': 'token đầu theo luật gốc T=1 (`nocheck`)', 'lead': 'chỉ thứ tự (`lead`)', 'opendet': 'bảng + thứ tự của Det (`opendet`)', 'egi_i15': 'EGI, khởi đầu 1,5', 'egi_i30': 'EGI, khởi đầu 3',
        'of_p1': 'OpenFirst, số mũ 1', 'of_p5': 'OpenFirst, số mũ 5', 'of_h2': 'OpenFirst, phẳng p^(1/2)', 'of_h8': 'OpenFirst, phẳng p^(1/8)', 'ar06': 'T=0,6', 'ar10': 'T=1,0'}
BASE = ['det_post', 'egi_paper', 'tlc_off32', 'tct', 'taps', 'eoser', 'srd', 'daedal', 'm3', 'lfstart2']  # lfstart2 is ours as well: it is compared, but not a baseline to beat
RIVAL, N = BASE[:-1], {'covtest': 95, 'inftest': 50, 'dev50': 50, 'short': 24}
OPEN = ('svp', 'distinct', 'rep4')
vn = lambda s: s.replace('.', ',').replace('-', '−')
num = lambda x, k=2: '–' if x is None or np.isnan(x) else vn(f'{x:.{k}f}')
gap = lambda x, k=2: vn(f'{x[0]:+.{k}f} [{x[1]:.{k}f}; {x[2]:.{k}f}]')
clean = lambda t: (t or '').strip()
key = lambda r: f"{r['model']}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}"


def name(arm):
    a, _, c = arm.partition('~')
    return NAME.get(a, f'`{a}`') + {'': '', 's64': ', 64 bước', 't09': ', T=0,9', 't12': ', T=1,2', 't15': ', T=1,5'}[c]


def read(path):
    path = Path(path)
    if not path.exists():
        return []
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as f:
        out = []
        for l in f:
            try:
                out.append(json.loads(l))
            except ValueError:
                pass  # a line that is being written right now
        return out


def similar(rows, S, folder):
    """cosine similarities of the eight texts of every open-ended cell: BGE-M3, first vector, 512 tokens, as in the partner's scoring"""
    todo = {key(r): [clean(t) for t in r['texts']] for r in rows if r['data'] in ('inftest', 'infchat') and key(r) not in S}
    if not todo:
        return
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModel.from_pretrained(folder, dtype=torch.float32).eval().to(device)
    texts, vec = sorted({t for v in todo.values() for t in v}, key=len), {}
    with torch.inference_mode():
        for k in range(0, len(texts), 32):
            enc = tok([t or ' ' for t in texts[k:k + 32]], padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
            vec.update(zip(texts[k:k + 32], torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu()))
    for k, v in todo.items():
        x = torch.stack([vec[t] for t in v])
        S[k] = [[round(float(z), 4) for z in row] for row in x @ x.T]


def slim(r):
    """what the tables need: no token lists except the first token of every draft and the step that wrote it"""
    r = dict(r)
    ids, order = r.pop('ids', None), r.pop('order', None)
    for k in ('floor', 'yes', 'opening', 'backend', 'check_rows', 'mass'):
        r.pop(k, None)
    if ids:
        r['head'] = [x[0] if x else None for x in ids]
    if order:
        r['order'] = [[o[0]] for o in order]
    if r['arm'] != 'openfirst':
        r.pop('options', None)
    return r


def flip(v, n=20000):
    """two-sided p of a paired sign-flip test"""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    m = np.abs(np.random.default_rng(0).choice([-1., 1.], (n, len(v))) @ v)
    return float((1 + (m >= abs(v.sum()) - 1e-12).sum()) / (n + 1))


def holm(p):
    out, low = {}, 0.
    for i, a in enumerate(sorted(p, key=p.get)):
        low = max(low, min(1., (len(p) - i) * p[a]))
        out[a] = low
    return out


class Tables:
    def __init__(self, rows, S, failed, timing):
        self.S, self.failed, self.timing, self.text, self.data = S, failed, timing, [], {}
        self.R = collections.defaultdict(list)
        for r in {key(r): r for r in rows}.values():
            self.R[r['model'], r['data']].append(r)

    def say(self, *lines):
        self.text += lines

    def table(self, head, rows):
        self.say('', '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head), *('| ' + ' | '.join(map(str, r)) + ' |' for r in rows), '')

    def units(self, model, data, seeds=None):
        """arm -> question -> one dict per seed; only arms that have every question"""
        f = closed if data in ('covtest', 'dev50') else lambda r: dict(score(r['texts'], self.S[key(r)]), row=r)
        R = [r for r in self.R[model, data] if (seeds is None or r['seed'] in seeds or r['arm'] == 'srd') and (data in ('covtest', 'dev50') or key(r) in self.S)]
        return {a: q for a, q in units(R, f).items() if len(q) >= N[data]}

    def seeds(self, model, data, arm='openfirst'):
        have = collections.Counter(r['seed'] for r in self.R[model, data] if r['arm'] == arm)
        return sorted(s for s, n in have.items() if n >= N[data])

    # -- main table, paired differences, criteria
    def main(self, m):
        sc, so = self.seeds(m, 'covtest'), self.seeds(m, 'inftest')
        C, O = (self.units(m, d, s) if s else {} for d, s in (('covtest', sc), ('inftest', so)))
        if 'openfirst' not in C and 'openfirst' not in O:
            return
        self.say(f'## {MODEL[m]}', '', f'CoverageQA test 95 câu, seed {", ".join(map(str, sc)) or "chưa đủ"}; InfChat test 50 prompt, seed {", ".join(map(str, so)) or "chưa đủ"}. SRD tất định nên một seed.')
        keep, rows = self.data.setdefault(m, {}), []
        spend = lambda D, a, f: np.mean([f(x['row']) for u in D[a].values() for x in u]) if a in D else None
        for a in ['openfirst'] + BASE:
            if a in C or a in O:
                v = {**({k: mean(C, a, k) for k in CLOSED} if a in C else {}), **({k: mean(O, a, k) for k in OPEN} if a in O else {})}
                v.update(sequences=spend(C, a, lambda r: r['cost']['sequences'] if 'cost' in r else np.nan), calls=spend(C, a, lambda r: r['cost']['calls'] if 'cost' in r else np.nan))
                keep.setdefault('means', {})[a] = v
                rows.append([f'**{name(a)}**' if a == 'openfirst' else name(a), *(num(v.get(k), n) for k, n in (('acc', 2), ('recall', 2), ('groups', 2), ('svp', 4), ('distinct', 2), ('rep4', 4), ('sequences', 0), ('calls', 0)))])
        self.table(['Phương pháp', 'Acc', 'Recall@8', 'Đáp án đúng khác nhau', 'SVP', 'Distinct-K', 'Lặp 4-gram', 'Chuỗi/câu', 'Lượt gọi/câu'], rows)
        d, e, p, q = {}, {}, {}, {}
        for a in BASE:
            if a in C and 'openfirst' in C:
                x = diff(C, 'openfirst', a, CLOSED, equal)
                d[a], p[a] = {k: ci(x, k) for k in (*CLOSED, 'equal-hit')}, flip([u['recall'] for u in x.values()])
            if a in O and 'openfirst' in O:
                x = diff(O, 'openfirst', a, OPEN)
                e[a], q[a] = ci(x, 'svp'), flip([u['svp'] for u in x.values()])
        hp, hq = holm(p), holm(q)
        self.table(['OpenFirst trừ', 'Acc', 'Recall@8', 'p Holm', 'Đáp án đúng khác nhau', 'Ở cùng số lượt đúng', 'SVP', 'p Holm'],
                   [[name(a), *([gap(d[a]['acc']), gap(d[a]['recall']), num(hp[a], 4), gap(d[a]['groups']), gap(d[a]['equal-hit'])] if a in d else ['–'] * 5), *([gap(e[a], 4), num(hq[a], 4)] if a in e else ['–'] * 2)] for a in BASE if a in d or a in e])
        keep.update(closed=d, open=e, holm_recall=hp, holm_svp=hq, seeds=[sc, so])
        M, out = keep['means'], []
        for code, k, n in (('T1 Acc', 'acc', 2), ('T2 Recall@8', 'recall', 2), ('T3 SVP', 'svp', 4)):
            other = {a: M[a][k] for a in RIVAL if a in M and k in M[a]}
            if k in M.get('openfirst', {}) and other:
                b = max(other, key=other.get)
                out.append([code, f"{num(M['openfirst'][k], n)}; cao nhất trong baseline {num(other[b], n)} ({name(b)})", M['openfirst'][k] > other[b] if len(other) == len(RIVAL) else None])
        got = lambda code, k, arms: out.append([code, '; '.join(f'{name(a)} {gap(d[a][k])}' for a in arms if a in d), all(d[a][k][1] > 0 for a in arms) if all(a in d for a in arms) else None])
        got('T4 Recall@8, cận dưới > 0', 'recall', ('egi_paper', 'm3', 'det_post'))
        if 'det_post' in d:
            out.append(['T5 Acc trừ Det, cận dưới ≥ −3', gap(d['det_post']['acc']), d['det_post']['acc'][1] >= -3])
        if 'rep4' in M.get('openfirst', {}):
            out.append(['T6 lặp 4-gram < 0,02', num(M['openfirst']['rep4'], 4), M['openfirst']['rep4'] < .02])
        got('T7 cùng số lượt đúng, cận dưới > 0', 'equal-hit', ('m3', 'det_post'))
        self.table(['Tiêu chí', 'Kết quả trên các seed ở đây', ''], [[c, t, 'thiếu ô' if ok is None else 'đạt' if ok else '**không**'] for c, t, ok in out])
        keep['criteria'] = {c: ok if ok is None else bool(ok) for c, _, ok in out}

    # -- controls
    def parts(self, m):
        for data, arms, cols in (('covtest', plan.PARTS.split(), (*CLOSED, 'equal-hit')), ('inftest', ['nocheck', 'lead', 'opendet'], OPEN)):
            s = self.seeds(m, data, 'lead')
            D = self.units(m, data, s) if s else {}
            arms = [a for a in arms if a in D]
            if 'openfirst' in D and arms:
                x = {a: diff(D, 'openfirst', a, CLOSED if data == 'covtest' else OPEN, equal if data == 'covtest' else None) for a in arms}
                x = {a: {k: ci(v, k) for k in cols} for a, v in x.items()}
                self.data.setdefault(m, {})[f'parts_{data}'] = x
                self.say(f"**Bỏ từng phần, {'CoverageQA' if data == 'covtest' else 'InfChat'}, seed {', '.join(map(str, s))}:** OpenFirst trừ bản đã bỏ.")
                self.table(['Bản đối chứng', *({'acc': 'Acc', 'recall': 'Recall@8', 'groups': 'Đáp án đúng khác nhau', 'equal-hit': 'Ở cùng số lượt đúng', 'svp': 'SVP', 'distinct': 'Distinct-K', 'rep4': 'Lặp 4-gram'}[k] for k in cols)],
                           [[name(a), *(gap(x[a][k], 4 if k in ('svp', 'rep4') else 2) for k in cols)] for a in arms])

    def first(self, m):
        D = self.units(m, 'covtest', (404, 505))
        when, hot, keep = [a for a in ('when1', 'when4', 'when8', 'when16', 'when24', 'when32') if a in D], [a for a in ('hot0', 'hot1', 'hot2', 'hot3') if a in D], self.data.setdefault(m, {})
        if when:
            self.say('**Lúc ghi token đầu** (thứ tự của Det, luật của mọi token giữ nguyên, chỉ ép bước ghi token đầu).')
            self.table(['Bước ghi token đầu', 'Acc', 'Recall@8', 'Đáp án đúng khác nhau'], [[a[4:], *(num(mean(D, a, k)) for k in CLOSED)] for a in when])
            keep['when'] = {a: {k: mean(D, a, k) for k in CLOSED} for a in when}
            if {'when1', 'when32'} <= set(when):
                x = diff(D, 'when1', 'when32', CLOSED, equal)
                v = keep['when1-when32'] = {k: ci(x, k) for k in (*CLOSED, 'equal-hit')}
                self.say(f"Bước 1 trừ bước 32: Recall@8 {gap(v['recall'])} ({'đạt' if v['recall'][1] > 0 else 'không đạt'}), Acc {gap(v['acc'])}, đáp án đúng khác nhau {gap(v['groups'])}, ở cùng số lượt đúng {gap(v['equal-hit'])}.", '')
        lead = self.units(m, 'covtest')
        if hot and 'lead' in lead:
            D['lead'] = lead['lead']
            x = {a: diff(D, a, 'lead', CLOSED) for a in hot}
            v = keep['hot'] = {a: {k: ci(x[a], k) for k in CLOSED} for a in hot}
            self.say('**Làm phẳng đúng một ô** (thứ tự của `lead`, luật p^(1/4) chỉ ở ô đó), trừ `lead`.')
            self.table(['Ô được làm phẳng', 'Acc', 'Recall@8', 'Đáp án đúng khác nhau'], [[f'thứ {int(a[3:]) + 1}', *(gap(v[a][k]) for k in CLOSED)] for a in hot])
            if len(hot) == 4:
                y = keep['hot0-other'] = {a: ci(diff(D, 'hot0', a, CLOSED), 'groups') for a in hot[1:]}
                self.say('Ô thứ nhất trừ ô khác, số đáp án đúng khác nhau: ' + '; '.join(f'ô {int(a[3:]) + 1}: {gap(z)}' for a, z in y.items()) + f". {'Đạt' if all(z[1] > 0 for z in y.values()) else 'Không đạt'}.", '')

    def trade(self, m):
        D = self.units(m, 'covtest')
        arms = [a for a in D if '~' in a or a.startswith(('egi_i', 'of_'))]
        if not arms or 'openfirst' not in D:
            return
        order = [a for b in ('openfirst', 'of_p1', 'of_p5', 'of_h2', 'of_h8', 'det_post', 'egi_paper', 'egi_i15', 'egi_i30', 'tlc_off32', 'lfstart2') for a in (b, *(f'{b}~{t}' for t in ('t09', 't12', 't15', 's64'))) if a in D]
        v = {a: {k: mean(D, a, k) for k in CLOSED} for a in order}
        self.data.setdefault(m, {})['trade'] = v
        self.say('**Đánh đổi khi đổi nhiệt độ hoặc gấp đôi số bước**, CoverageQA. Bản 64 bước dùng 512 chuỗi mỗi câu, gấp đôi OpenFirst.')
        self.table(['Bản', 'Acc', 'Recall@8', 'Đáp án đúng khác nhau'], [[name(a), *(num(v[a][k]) for k in CLOSED)] for a in order])
        others = [a for a in order if not a.startswith(('openfirst', 'of_'))]
        above = [name(a) for a in others if v[a]['acc'] >= v['openfirst']['acc'] and v[a]['recall'] >= v['openfirst']['recall']]
        self.say('Baseline có cả Acc lẫn Recall@8 bằng hoặc hơn OpenFirst: ' + (', '.join(above) or 'không có') + '.', '')

    def left(self):
        rows = []
        for a, b in (('dream', 'qwen'), ('dream_base', 'qwen_base'), ('llada', 'llama'), ('llada_base', 'llama_base')):
            A, B = self.units(a, 'covtest'), self.units(b, 'covtest')
            for arm in ('ar06', 'ar10'):
                if arm in B and 'det_post' in A:
                    D = {'d': A['det_post'], 'l': B[arm]}
                    x = diff(D, 'd', 'l', CLOSED, equal)
                    v = {k: ci(x, k) for k in (*CLOSED, 'equal-hit')}
                    self.data.setdefault('left', {})[f'{a}|{b}|{arm}'] = dict(v, means={m: {k: mean(D, m, k) for k in CLOSED} for m in D})
                    rows.append([f'{MODEL[a]}, Det', f'{MODEL[b]}, {name(arm)}', *(f"{num(mean(D, 'd', k))} / {num(mean(D, 'l', k))}" for k in CLOSED), gap(v['equal-hit'])])
        if rows:
            self.say('## Mô hình khuếch tán so với mô hình trái sang phải cùng họ (RQ1)', '', 'CoverageQA test, khuếch tán / trái sang phải. Cột cuối: hiệu số đáp án đúng khác nhau ở cùng số lượt đúng.')
            self.table(['Khuếch tán', 'Trái sang phải', 'Acc', 'Recall@8', 'Đáp án đúng khác nhau', 'Ở cùng số lượt đúng'], rows)
        rows = [[MODEL[m], name(a), num(mean(O, a, 'svp'), 4), num(mean(O, a, 'distinct')), num(mean(O, a, 'rep4'), 4)] for m in plan.MODELS for O in [self.units(m, 'inftest')] for a in ('det_post', 'openfirst', 'ar06', 'ar10') if a in O]
        if rows:
            self.table(['InfChat test', 'Cách sinh', 'SVP', 'Distinct-K', 'Lặp 4-gram'], rows)

    def short(self):
        from src.metrics.h1_h2 import per_sample_fourgram_repeat
        from src.metrics.short_answer import evaluate_short_answer_compliance
        items, rows = {r['id']: r for r in read('data/short_answer_suite.jsonl')}, []
        for m in plan.TWO:
            G = collections.defaultdict(list)
            for r in self.R[m, 'short']:
                G[r['arm']].append((np.mean([evaluate_short_answer_compliance(t or '', items[r['id']])['compliant'] for t in r['texts']]), np.mean([per_sample_fourgram_repeat(clean(t)) for t in r['texts']])))
            for a in ['openfirst'] + BASE:
                if a in G:
                    c, w = np.mean(G[a], 0)
                    self.data.setdefault(m, {}).setdefault('short', {})[a] = [float(c), float(w)]
                    rows.append([MODEL[m], name(a), len(G[a]), num(c, 3), num(w, 4)])
        if rows:
            self.say('## 24 câu ngắn', '', 'Yêu cầu: tuân thủ ≥ 0,85 và lặp 4-gram < 0,02.')
            self.table(['Mô hình', 'Phương pháp', 'Ô', 'Tuân thủ', 'Lặp 4-gram'], rows)

    def dev(self):
        for m in ('dream_base', 'llada_base'):
            D = self.units(m, 'dev50')
            if 'openfirst' in D:
                self.say(f'**{MODEL[m]}, 50 câu dev, một seed**')
                self.table(['Phương pháp', 'Acc', 'Recall@8', 'Đáp án đúng khác nhau'], [[name(a), *(num(mean(D, a, k)) for k in CLOSED)] for a in ['openfirst', 'beta0'] + BASE if a in D])

    def there(self, m):
        """what the first-token table already holds: right answers among the options, how well probability and self-check rank them, and what each law of the first token should give. The answer finished in the table stands for the final one. Descriptive."""
        from experiments.reach_dev.pool.lfcode.run_night import load
        from src.metrics.knowledge import match_coverageqa_group
        gold, seen, X = {r['id']: r for r in load('covtest')}, {}, collections.defaultdict(list)
        for r in self.R[m, 'covtest']:
            if r['arm'] == 'openfirst' and (r.get('options') or {}).get('said') and r['options'].get('odds'):
                seen.setdefault(r['id'], r['options'])
        if len(seen) < 90 or not set(seen) <= set(gold):
            return
        for i, o in seen.items():
            g = [match_coverageqa_group(s.strip(), gold[i]['answers'], gold[i].get('category')) if s.strip() else None for s in o['said']]
            ok, p, odds = np.array([x is not None for x in g]), np.array(o['p'], float), np.array(o['odds'], float)
            X['first'].append(100. * ok[int(p.argmax())])
            X['any'].append(100. * ok.any())
            X['answers'].append(len({x for x in g if x is not None}))
            for k, w in (('raw', p), ('flat', p ** .25), ('ours', np.array(o['w'], float))):
                pi = collections.defaultdict(float)
                for x, y in zip(g, w / w.sum()):
                    pi[x] += y
                pi.pop(None, None)
                X[k].append((100 * sum(pi.values()), sum(1 - (1 - y) ** 8 for y in pi.values())))
            if ok.any() and not ok.all():
                rank = lambda s: 100 * float(np.mean((s[ok][:, None] > s[~ok][None]) + .5 * (s[ok][:, None] == s[~ok][None])))
                X['by p'].append(rank(p))
                X['by check'].append(rank(odds))
        D, says = self.units(m, 'covtest'), lambda k: '%s [%s; %s]' % tuple(num(x, 1 if k != 'answers' else 2) for x in interval(X[k]))
        real = lambda a: f"{num(mean(D, a, 'acc'))} / {num(mean(D, a, 'groups'))}" if a in D else '–'
        self.data.setdefault(m, {})['there'] = {k: [float(x) for x in np.mean(v, 0)] if k in ('raw', 'flat', 'ours') else [float(x) for x in interval(v)] for k, v in X.items()}
        self.say(f'**Đáp án có sẵn ở token đầu**, {len(seen)} câu, tính từ bảng lập trước khi viết bản nháp nào. Chỉ mô tả.', '',
                 f"- Lựa chọn khả dĩ nhất đúng ở {says('first')}% số câu; có ít nhất một lựa chọn đúng ở {says('any')}% số câu.",
                 f"- Số đáp án đúng khác nhau trong các lựa chọn: {says('answers')}. Tám bản nháp đưa ra: Det {num(mean(D, 'det_post', 'groups')) if 'det_post' in D else '–'}, OpenFirst {num(mean(D, 'openfirst', 'groups')) if 'openfirst' in D else '–'}.",
                 f"- Số cặp đúng–sai được xếp đúng: xác suất {says('by p')}%, tự chấm {says('by check')}%.", '')
        self.table(['Luật của token đầu', 'Bảng dự đoán: Acc / số đáp án', 'Chạy thật'], [[n, f'{num(self.data[m]["there"][k][0])} / {num(self.data[m]["there"][k][1])}', real(a)] for n, k, a in (('gốc, T=1 (`nocheck`)', 'raw', 'nocheck'), ('làm phẳng (`beta0`)', 'flat', 'beta0'), ('OpenFirst', 'ours', 'openfirst'))])

    def curve(self):
        """expected Recall@K of K independent drafts out of all drafts of a question"""
        sizes, rows = (1, 2, 4, 8, 16, 24, 40), []
        for m in plan.MODELS:
            G = collections.defaultdict(lambda: collections.defaultdict(list))
            for r in self.R[m, 'covtest']:
                if r['arm'] in ('openfirst', 'det_post', 'egi_paper', 'tlc_off32', 'daedal', 'lfstart2', 'ar06', 'ar10'):
                    G[r['arm']][r['id']].append(r)
            for a, q in G.items():
                n = min(len({r['seed'] for r in u}) for u in q.values()) * 8
                if len(q) >= 95:
                    v = [np.mean([100 / u[0]['gold_count'] * sum(1 - comb(8 * len(u) - c, k) / comb(8 * len(u), k) for c in collections.Counter(h for r in u for h in hit(r)).values()) for u in q.values()]) if k <= n else None for k in sizes]
                    self.data.setdefault(m, {}).setdefault('curve', {})[a] = v
                    rows.append([MODEL[m], name(a), *(num(x) for x in v)])
        if rows:
            self.say('## Recall@K', '', 'Số trung bình của K bản nháp lấy ngẫu nhiên trong mọi bản nháp độc lập của câu đó, không chạy thêm.')
            self.table(['Mô hình', 'Phương pháp', *(f'K={k}' for k in sizes)], rows)

    def time(self):
        rows = []
        for m in plan.TWO:
            for d, title in (('dev50', 'câu ngắn, 64 token'), ('infchat', 'câu mở, 128 token')):
                G = collections.defaultdict(list)
                for r in self.timing:
                    if (r['model'], r['data']) == (m, d):
                        G[r['arm']].append((r['seconds'], r['cost']['calls'], r['cost']['sequences']))
                for a in ['openfirst'] + BASE:
                    if a in G:
                        rows.append([MODEL[m], title, name(a), len(G[a]), num(np.median([x[0] for x in G[a]])), *(num(np.mean([x[i] for x in G[a]]), 0) for i in (1, 2))])
        if rows:
            self.say('## Thời gian, chạy một mình trên card', '', 'Trung vị số giây cho một câu, tám bản nháp.')
            self.table(['Mô hình', 'Loại câu', 'Phương pháp', 'Số câu', 'Giây', 'Lượt gọi model', 'Chuỗi'], rows)

    def write(self, out):
        n = sum(map(len, self.R.values()))
        self.say('# Kết quả chạy thêm trên B200', '', f"Lập lúc {time.strftime('%d/%m/%Y %H:%M')} từ {n} ô. Cách đọc đã khoá trước trong `PREREG_B200.md`. Khoảng tin cậy 95%, bootstrap 20.000 lần theo câu. Bảng chỉ hiện những bản đã đủ câu.", '')
        for m in ('llada', 'dream', 'dream_base', 'llada_base'):
            for step in (self.main, self.parts, self.there, self.first, self.trade):
                step(m)
        for step in (self.left, self.short, self.dev, self.curve, self.time):
            step()
        lost = {k: v for k, v in self.failed.items() if k != 'models' and k.split('|')[0] not in self.failed.get('models', {})}
        self.say('## Chỗ thiếu', '', *(f"- Không chạy {MODEL.get(k, k)}: {v}" for k, v in self.failed.get('models', {}).items()), f'- Ô lỗi: {len(lost)}.')
        groups = collections.Counter(tuple(k.split('|')[:3]) for k in lost)
        self.say(*(f'  - {m}, {d}, {a}: {c} ô' for (m, d, a), c in groups.most_common(30)))
        (out / 'BANG_B200.md').write_text('\n'.join(self.text) + '\n')
        (out / 'bang_b200.json').write_text(json.dumps(self.data, ensure_ascii=False))


def main(out, *more):
    out = Path(out)
    rows, failed = [slim(r) for r in read(out / 'cells.jsonl')] or read(out / 'cells_slim.jsonl.gz'), json.loads((out / 'failed.json').read_text()) if (out / 'failed.json').exists() else {}
    S = json.loads((out / 'sims.json').read_text()) if (out / 'sims.json').exists() else {}
    models = json.loads((out / 'models.json').read_text()) if (out / 'models.json').exists() else {}
    similar(rows, S, models.get('scorer'))
    (out / 'sims.json').write_text(json.dumps(S))
    with gzip.open(out / 'cells_slim.jsonl.gz', 'wt') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    for folder in map(Path, more):
        rows = read(folder / 'cells_slim.jsonl.gz') + rows
        S = {**json.loads((folder / 'sims.json').read_text()), **S}
    Tables(rows, S, failed, read(out / 'timing.jsonl')).write(out)
    with tarfile.open(out / 'ket_qua_b200.tar.gz', 'w:gz') as t:
        for n in ('BANG_B200.md', 'bang_b200.json', 'cells_slim.jsonl.gz', 'sims.json', 'timing.jsonl', 'check.jsonl', 'failed.json', 'models.json'):
            if (out / n).exists():
                t.add(out / n, n)
        for p in (Path('b200.log'), Path('SHA256SUMS')):
            if p.exists():
                t.add(p, p.name)
    print(time.strftime('%d/%m %H:%M:%S'), len(rows), 'ô đã vào bảng', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

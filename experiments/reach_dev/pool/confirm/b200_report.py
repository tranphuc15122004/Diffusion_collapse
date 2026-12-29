"""Tables of PREREG_CONFIRM.md. Units are questions or prompts; every arm is first averaged over its seeds inside a unit; two arms are compared on the seeds that both have; intervals: 20,000 bootstrap samples of units.
usage: python -m experiments.reach_dev.pool.confirm.b200_report out
Reads out/cells.jsonl, out/timing.jsonl and old_cells.jsonl.gz of this folder (cells of the main run on the two test sets). The numbers of a set of plan.SPEC are written only when all of its cells are there.
Writes out/BANG_XAC_NHAN.md, out/xac_nhan.json, out/cells_slim.jsonl.gz, out/sims.json and an archive with the name of the folder out. A level of plan.DONE is left out of the table unless some of its cells are in out"""
import collections, gzip, json, sys, tarfile, time, warnings
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.confirm.plan import ASK, COV, CUT, DONE, FRAME, HOT, INF, LEVELS, NEWO, NEWQ, ONE, PART, SENT, SPEC, code, lines
from experiments.reach_dev.pool.lfcode.b200_report import key, read, similar
from experiments.reach_dev.pool.lfcode.night_tables import CLOSED, interval
from experiments.reach_dev.pool.m3lf.analyze import equal
from experiments.reach_dev.pool.m3lf.open_text import score
from experiments.reach_dev.pool.position.arms import place

MODEL = {'llada': 'LLaDA-8B-Instruct', 'dream': 'Dream-v0-Instruct-7B'}
NAME = {'openfirst': 'OpenFirst', 'det_post': 'Det', 'egi_paper': 'EGI', 'daedal': 'DAEDAL', 'tct': 'TCT', 'tlc_off32': 'TLC', 'eoser': 'EOSER', 'taps': 'TAPS'}
NAME.update({a: NAME[b] + ', có cắt' for a, b in CUT.items()})
NAME.update({f'{a}~{t}': f'{NAME[a]}, T={v}' for a in CUT for t, v in (('t09', '0,9'), ('t12', '1,2'))})
NAME.update(ask_any='Det, dặn "chọn ngẫu nhiên"', ask_rare='Det, dặn "đáp án ít người nêu"', ask_list='Det, liệt kê 5 rồi rút 1')
NAME.update(lead='từ trái sang phải, T=0,6', hota='rút rộng token đầu của đáp án', egi_check='EGI + bộ tự chấm', opendet='token đầu của OpenFirst, rồi Det', fork='token đầu theo luật gốc, rồi Det', nocheck='token đầu theo luật gốc, rồi thứ tự của OpenFirst',
            when1='chọn đầu tiên, phần sau thấy nó', blind1='chọn đầu tiên, phần sau không thấy nó', seen32='chọn sau cùng, phần sau viết lại', when32='chọn sau cùng, phần sau không viết lại', listonly='chỉ rút từ danh sách', **{f'hot{j}': f'rút rộng token {j + 1}' for j in range(5)})
SIZE = {COV: 95, INF: 50, NEWQ: 63, NEWO: 60, ONE: 200, PART: 39, SENT: 95}
SHORT = (COV, NEWQ, PART, SENT)  # scored by accepted answers
OPEN = ('svp', 'distinct', 'both_valid', 'distance', 'rep4')
HEAD = {'acc': 'Acc', 'any': 'ít nhất 1 lượt đúng (%)', 'recall': 'Recall@8', 'groups': '#Ans', 'equal': '#Ans ở cùng số lượt đúng', 'svp': 'SVP', 'distinct': '#Ideas', 'both_valid': 'cặp dùng được', 'distance': 'khoảng cách', 'rep4': 'lặp 4-gram'}
DIGITS = {'svp': 4, 'both_valid': 3, 'distance': 3, 'rep4': 4}
ALIKE = {'62 câu, bỏ newr_023': {'newr_023'}, '61 câu, bỏ cả newr_010': {'newr_023', 'newr_010'}}  # share 40% or more of their accepted answers with a development or test question
FRESH = {f'newopen_{k:03d}' for k in (2, 6, 7, 8, 9, 10, 11, 12, 14, 16, 17, 20, 24, 35, 42, 47, 48, 52, 56)}  # never decoded before; the other 41 were, on 23 December, by other arms, and nobody read or scored the drafts
vn = lambda s: s.replace('.', ',').replace('-', '−')
num = lambda x, k: vn(f'{x:.{DIGITS.get(k, 2)}f}')
gap = lambda v, k: vn('{0:+.{d}f} [{1:.{d}f}; {2:.{d}f}]'.format(*v, d=DIGITS.get(k, 2)))


class Set:
    """the cells of one data set and one model"""
    def __init__(self, rows, names):
        self.names, self.at = names, collections.defaultdict(dict)
        for r in rows:
            self.at[r['arm']][r['seed'], r['id']] = r
        self.ids = sorted({i for d in self.at.values() for _, i in d})

    def seeds(self, *arms):
        """the seeds in which each of these arms has every question"""
        full = [{s for s, _ in self.at[a] if all((s, i) in self.at[a] for i in self.ids)} for a in arms]
        return sorted(set.intersection(*full))

    def mean(self, a, k, seeds, ids=None):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # the mean distance of a prompt without two usable drafts
            return np.array([np.nanmean([self.at[a][s, i]['v'][k] for s in seeds]) for i in ids or self.ids])

    def minus(self, a, b, seeds, ids=None):
        ids = ids or self.ids
        d = {k: self.mean(a, k, seeds, ids) - self.mean(b, k, seeds, ids) for k in self.names}
        if 'groups' in d:
            d['equal'] = [np.mean([equal(self.at[a][s, i], self.at[b][s, i]) for s in seeds]) for i in ids]
        return {k: interval(v) for k, v in d.items()}


class Tables:
    def __init__(self, new, old, S, timing=()):
        self.text, self.data, self.S, self.timing = [], {}, S, timing
        self.count = collections.Counter((r['data'], r['model'], r['arm']) for r in new)
        rows = collections.defaultdict(list)
        for r in (*old, *new):
            r = dict(r)
            if r['data'] in SHORT:
                r['v'] = {k: f(r) for k, f in CLOSED.items()}
            elif r['data'] == ONE:
                r['v'] = {'acc': CLOSED['acc'](r), 'any': 100. * any(g is not None for g in r['groups'])}
            elif 'v' not in r:
                k = key(dict(r, data=INF))
                if k not in S:
                    continue
                r['v'] = {k: float(v) for k, v in score(r['texts'], S[k]).items() if k in OPEN}
            rows[r['data'], r['model']].append(r)
        self.set = {(d, m): Set(rows[d, m], tuple(CLOSED) if d in SHORT else ('acc', 'any') if d == ONE else OPEN) for d in SIZE for m in MODEL}

    def table(self, head, rows):
        self.text += ['', '| ' + ' | '.join(head) + ' |', '|---|' + '---:|' * (len(head) - 1), *('| ' + ' | '.join(r) + ' |' for r in rows)]

    def means(self, D, arms, keep, ids=None, title='Bản'):
        """arms: list of (arm, seeds)"""
        self.table([title, 'Seed', *(HEAD[k] for k in D.names)], [[NAME[a], str(len(s)), *(num(keep.setdefault('means', {}).setdefault(a, {}).setdefault(k, float(np.nanmean(D.mean(a, k, s, ids)))), k) for k in D.names)] for a, s in arms])

    def gaps(self, D, title, pairs, keep, ids=None):
        """pairs: list of (row name, a, b, seeds)"""
        names, rows = (*D.names, 'equal') if 'groups' in D.names else D.names, []
        for n, a, b, s in pairs:
            v = D.minus(a, b, s, ids)
            keep.setdefault('gaps', {})[f'{a}-{b}'] = v
            rows.append([n, *(gap(v[k], k) for k in names)])
        self.table([title, *(HEAD[k] for k in names)], rows)
        return keep['gaps']

    def say(self, *lines):
        self.text += ['', *lines]

    verdict = staticmethod(lambda ok: '**đạt**' if ok else '**không đạt**')

    def whole(self, data, m, part=0):
        """whether every cell of this part of a set is there for this model; says so if not"""
        arms, seeds = SPEC[data][part]
        n, need = sum(self.count[data, m, a] for a in arms), SIZE[data] * len(arms) * len(seeds)
        self.say(f'**{MODEL[m]}**' + ('' if n >= need else f': mới có {n}/{need} ô, chưa tính gì. Số chỉ được đọc khi đủ.'))
        return n >= need

    def better(self, D, arms):
        """the arms whose mean accuracy and recall are both at least those of OpenFirst in the same seeds"""
        return [a for a, s in arms if all(D.mean(a, k, s).mean() >= D.mean('openfirst', k, s).mean() for k in ('acc', 'recall'))]

    # -- the same cut for five baselines
    def cut(self, data, title):
        self.say(f'## {title}')
        for m in MODEL:
            D, keep = self.set[data, m], self.data.setdefault(f'cut {data}', {}).setdefault(m, {})
            have = [(a, b, s) for a, b in CUT.items() if len(D.ids) == SIZE[data] and (s := D.seeds('openfirst', a, b))]
            self.say(f'**{MODEL[m]}**' + ('' if have else ': chưa đủ ô'))
            if not have:
                continue
            most = max((s for *_, s in have), key=len)
            self.means(D, [('openfirst', most), *(x for a, b, s in have for x in ((b, s), (a, s)))], keep)
            self.gaps(D, 'OpenFirst trừ', [(NAME[a], 'openfirst', a, s) for a, b, s in have], keep)
            self.gaps(D, 'Có cắt trừ không cắt', [(NAME[b], a, b, s) for a, b, s in have], keep)
            if data == COV:
                both = self.better(D, [(a, s) for a, b, s in have])
                wait = [NAME[a] for a in CUT if a not in {x[0] for x in have}]
                keep['above on both'] = both
                self.say('Bản có cắt vừa có Acc vừa có Recall@8 bằng hoặc hơn OpenFirst: ' + (', '.join(NAME[a] for a in both) or 'không có') + '. Tiêu chí B1 ' + (self.verdict(not both) if both or not wait else 'chưa kết luận, còn thiếu ' + ', '.join(wait)) + '.')

    # -- the two sets that were kept back
    def fresh(self, data, title, tests, parts):
        """tests: (name, other arms, measure, bound); parts: name -> ids that stay"""
        self.say(f'## {title}')
        arms, seeds = SPEC[data][0]
        for m in MODEL:
            D, keep = self.set[data, m], self.data.setdefault(data, {}).setdefault(m, {})
            if not self.whole(data, m):
                continue
            self.means(D, [(a, seeds) for a in arms], keep)
            V = self.gaps(D, 'OpenFirst trừ', [(NAME[a], 'openfirst', a, seeds) for a in arms[1:]], keep)
            keep['tests'] = {}
            for n, others, k, low in tests:
                ok = keep['tests'][n] = all(V[f'openfirst-{a}'][k][1] >= low if low else V[f'openfirst-{a}'][k][1] > 0 for a in others)
                self.say(f"- {n}: {self.verdict(ok)}. " + '; '.join(f"{NAME[a]} {gap(V[f'openfirst-{a}'][k], k)}" for a in others))
            if data == NEWO:
                r = keep['means']['openfirst']['rep4']
                keep['tests']['rep4'] = bool(r < .02)
                self.say(f"- Lặp 4-gram của OpenFirst dưới 0,02: {self.verdict(r < .02)}. {num(r, 'rep4')}")
            for name, stay in parts.items():
                ids = [i for i in D.ids if stay(i)]
                self.gaps(D, f'{name} ({len(ids)}): OpenFirst trừ', [(NAME[a], 'openfirst', a, seeds) for a in arms[1:]], keep.setdefault(name, {}), ids)

    # -- questions with one right answer
    def one(self):
        self.say('## 200 câu chỉ có một đáp án đúng (PopQA)')
        arms, seeds = SPEC[ONE][0]
        for m in MODEL:
            D, keep = self.set[ONE, m], self.data.setdefault(ONE, {}).setdefault(m, {})
            if not self.whole(ONE, m):
                continue
            for name, part in (('Cả 200 câu', ''), ('100 câu về chủ đề phổ biến', 'popqa_head'), ('100 câu về chủ đề ít gặp', 'popqa_tail')):
                ids, k = [i for i in D.ids if i.startswith(part)], keep.setdefault(name, {})
                self.means(D, [(a, seeds) for a in arms], k, ids, name)
                self.gaps(D, 'OpenFirst trừ', [(NAME[a], 'openfirst', a, seeds) for a in arms[1:]], k, ids)
            v = keep['Cả 200 câu']['gaps']['openfirst-det_post']['acc']
            keep['tests'] = {'H-M3': bool(v[1] >= -3)}
            self.say(f"- H-M3, Acc không kém Det quá 3 điểm (cận dưới ≥ −3): {self.verdict(v[1] >= -3)}. {gap(v, 'acc')}")

    # -- confidence order with another request
    def asked(self):
        self.say('## Dặn trong prompt thay cho đổi cách giải mã, CoverageQA test (95 câu)')
        for m in MODEL:
            D, keep = self.set[COV, m], self.data.setdefault('ask', {}).setdefault(m, {})
            have = [(a, s) for a in ASK if len(D.ids) == SIZE[COV] and (s := D.seeds('openfirst', 'det_post', a))]
            self.say(f'**{MODEL[m]}**' + ('' if have else ': chưa đủ ô'))
            if not have:
                continue
            most = max((s for _, s in have), key=len)
            self.means(D, [('openfirst', most), ('det_post', most), *have], keep)
            self.gaps(D, 'OpenFirst trừ', [(NAME[a], 'openfirst', a, s) for a, s in have], keep)
            self.gaps(D, 'Trừ Det với câu hỏi gốc', [(NAME[a], a, 'det_post', s) for a, s in have], keep)
            keep['above on both'] = both = self.better(D, have)
            self.say('Cách dặn vừa có Acc vừa có Recall@8 bằng hoặc hơn OpenFirst: ' + (', '.join(NAME[a] for a in both) or 'không có') + '.')
            if 'ask_list' in dict(have):
                L = [l for r in D.at['ask_list'].values() for l in r['list_groups']]
                x = keep['one list'] = dict(lines=float(np.mean([len(l) for l in L])), right=float(100 * np.mean([g is not None for l in L for g in l] or [0.])), different=float(np.mean([len({g for g in l if g is not None}) for l in L])))
                self.say(f"Một bản liệt kê có trung bình {num(x['lines'], '')} dòng, {num(x['right'], '')}% số dòng đúng, {num(x['different'], '')} đáp án đúng khác nhau.")

    # -- hot baselines with the cut
    def heat(self):
        self.say('## DAEDAL, TCT, TLC có cắt top-p ở nhiệt độ cao hơn, CoverageQA test (95 câu)')
        for m in MODEL:
            D, keep = self.set[COV, m], self.data.setdefault('heat', {}).setdefault(m, {})
            have = [(a, s) for a in HOT.split() if len(D.ids) == SIZE[COV] and (s := D.seeds('openfirst', a))]
            self.say(f'**{MODEL[m]}**' + ('' if have else ': chưa đủ ô'))
            if not have:
                continue
            self.means(D, [('openfirst', max((s for _, s in have), key=len)), *have], keep)
            self.gaps(D, 'OpenFirst trừ', [(NAME[a], 'openfirst', a, s) for a, s in have], keep)
            keep['above on both'] = both = self.better(D, have)
            self.say('Bản vừa có Acc vừa có Recall@8 bằng hoặc hơn OpenFirst: ' + (', '.join(NAME[a] for a in both) or 'không có') + '.')

    # -- where accepted answers part
    def parts(self, data, title, last, names):
        """last: the last token that some arm draws from the broad law; names: of the two registered tests"""
        self.say(f'## {title}: rút rộng ở token nào thì thêm được đáp án', 'Mỗi ô là số đáp án đúng khác nhau tăng thêm so với viết từ trái sang phải ở T=0,6, khi chỉ token đó được rút ở T=4.')
        arms, seeds = SPEC[data][0]
        for m in MODEL:
            D, keep = self.set[data, m], self.data.setdefault(data, {}).setdefault(m, {})
            if not self.whole(data, m):
                continue
            at = {i: place(D.at['lead'][seeds[0], i]['parting']) for i in D.ids}
            v = {(a, k): dict(zip(D.ids, D.mean(a, k, seeds))) for a in arms for k in ('groups', 'acc')}
            by = lambda p: [i for i in D.ids if min(at[i], last + 1) == p]
            keep['matrix'] = {p: dict(n=len(by(p)), added=[float(np.mean([v[f'hot{j}', 'groups'][i] - v['lead', 'groups'][i] for i in by(p)])) for j in range(last)]) for p in range(1, last + 2) if by(p)}
            self.table(['Đáp án tách nhau ở', 'Số câu', *(f'rút rộng token {j}' for j in range(1, last + 1))], [[f'token {p}' if p <= last else f'token {last + 1} trở đi', str(r['n']), *(vn(f'{x:+.2f}') for x in r['added'])] for p, r in keep['matrix'].items()])
            c = self.contrasts(D, at, v, last, seeds)
            if not c:
                self.say(f'Không có câu nào có đáp án tách nhau ở token 2 đến {last}.')
                continue
            keep['n'], keep['contrasts'], keep['tests'] = c.pop('n'), c, {names[0]: bool(c['own-first'][1] > 0), names[1]: bool(c['own-lead'][1] > 0)}
            self.say(f"Trên {keep['n']} câu tách nhau ở token 2 đến {last}:", f"- {names[0]}, rút rộng đúng token tách nhau hơn rút rộng token 1 (cận dưới > 0): {self.verdict(c['own-first'][1] > 0)}. {gap(c['own-first'], '')}; ở cùng số lượt đúng {gap(c['own-first equal'], '')}",
                     f"- {names[1]}, rút rộng đúng token tách nhau hơn không rút rộng (cận dưới > 0): {self.verdict(c['own-lead'][1] > 0)}. {gap(c['own-lead'], '')}; ở cùng số lượt đúng {gap(c['own-lead equal'], '')}; Acc {gap(c['own-lead acc'], '')}", f"- Rút rộng token 1 so với không rút rộng: {gap(c['first-lead'], '')}")

    def contrasts(self, D, at, v, last, seeds):
        late = [i for i in D.ids if 2 <= at.get(i, 0) <= last]
        if not late:
            return {}
        own = lambda i: f'hot{at[i] - 1}'
        minus = lambda k, a, b: interval([v[a(i), k][i] - v[b, k][i] for i in late])
        same = lambda a, b: interval([np.mean([equal(D.at[a(i)][s, i], D.at[b][s, i]) for s in seeds]) for i in late])
        return {'n': len(late), 'own-first': minus('groups', own, 'hot0'), 'own-lead': minus('groups', own, 'lead'), 'first-lead': minus('groups', lambda i: 'hot0', 'lead'), 'own-lead acc': minus('acc', own, 'lead'), 'own-first equal': same(own, 'hot0'), 'own-lead equal': same(own, 'lead')}

    # -- full sentences
    def sentence(self):
        self.say(f'## Trả lời bằng cả câu ("{FRAME} …"), 95 câu test', 'Cùng câu hỏi, cùng danh sách đáp án. Chỉ dạng trả lời khác đi, nên chỗ các đáp án tách nhau dời từ token đầu ra sau cụm mở đầu.')
        arms, seeds = SPEC[SENT][0]
        for m in MODEL:
            D, P, keep = self.set[SENT, m], self.set[COV, m], self.data.setdefault(SENT, {}).setdefault(m, {})
            if self.whole(SENT, m):
                self.means(D, [(a, seeds) for a in arms], keep)
                T = [t or '' for a in arms for r in D.at[a].values() for t in r['texts']]
                broad = [bool(l) for r in D.at['hota'].values() for l in r.get('opening') or []]
                keep['form'] = dict(frame=float(100 * np.mean([t.strip().lower().startswith(FRAME.lower()) for t in T])), words=float(np.median([len(t.split()) for t in T])), broad=float(100 * np.mean(broad or [0.])))
                self.say('{}% số bản nháp mở đầu đúng cụm "{}", trung vị {} từ một bản. {}% số bản `hota` có một lượt rút rộng.'.format(num(keep['form']['frame'], ''), FRAME, num(keep['form']['words'], ''), num(keep['form']['broad'], '')))
                V = self.gaps(D, 'Bản trước trừ bản sau', [('đầu đáp án − không rút rộng', 'hota', 'lead', seeds), ('đầu đáp án − token 1', 'hota', 'hot0', seeds), ('token 1 − không rút rộng', 'hot0', 'lead', seeds)], keep)
                keep['tests'] = {'H-S1': bool(V['hota-lead']['groups'][1] > 0), 'H-S2': bool(V['hota-hot0']['groups'][1] > 0)}
                self.say(f"- H-S1, rút rộng token đầu của đáp án hơn không rút rộng (cận dưới > 0): {self.verdict(keep['tests']['H-S1'])}. {gap(V['hota-lead']['groups'], '')}", f"- H-S2, cũng hơn rút rộng token 1 (cận dưới > 0): {self.verdict(keep['tests']['H-S2'])}. {gap(V['hota-hot0']['groups'], '')}")
                if P.ids == D.ids and set(seeds) <= set(P.seeds('lead', 'hot0')):
                    gain = lambda X: X.mean('hot0', 'groups', seeds) - X.mean('lead', 'groups', seeds)
                    v = keep['plain-sentence'] = interval(gain(P) - gain(D))
                    keep['tests']['H-S3'] = bool(v[1] > 0)
                    self.say(f"- H-S3, rút rộng token 1 giúp nhiều hơn khi trả lời ngắn (cận dưới > 0): {self.verdict(v[1] > 0)}. Chênh lệch {gap(v, '')}; khi trả lời ngắn {gap(interval(gain(P)), '')}, khi trả lời cả câu {gap(interval(gain(D)), '')}")
        self.say('### Các phương pháp khi trả lời bằng cả câu')
        self.methods(SENT, 1)

    def methods(self, data, part=0):
        """OpenFirst against other arms in another form of the 95 test questions, and each arm against itself in the usual form"""
        arms, seeds = SPEC[data][part]
        for m in MODEL:
            D, P, keep = self.set[data, m], self.set[COV, m], self.data.setdefault(f'methods {data}', {}).setdefault(m, {})
            if not self.whole(data, m, part):
                continue
            self.means(D, [(a, seeds) for a in arms], keep)
            self.gaps(D, 'OpenFirst trừ', [(NAME[a], 'openfirst', a, seeds) for a in arms if a != 'openfirst'], keep)
            both = [a for a in arms if P.ids == D.ids and set(seeds) <= set(P.seeds(a))]
            keep['change'] = {a: {k: interval(D.mean(a, k, seeds) - P.mean(a, k, seeds)) for k in D.names} for a in both}
            if both:
                self.table(['So với chính nó ở câu hỏi gốc', *(HEAD[k] for k in D.names)], [[NAME[a], *(gap(v[k], k) for k in D.names)] for a, v in keep['change'].items()])
            keep['above on both'] = above = self.better(D, [(a, seeds) for a in arms if a in ('det_post', 'egi_paper', 'egi_check')])
            self.say('Bản vừa có Acc vừa có Recall@8 bằng hoặc hơn OpenFirst: ' + (', '.join(NAME[a] for a in above) or 'không có') + '.')

    # -- the first token on the 95 test questions
    def group(self, title, arms, pairs, keep, note=''):
        """arms that belong together, on the seeds that all of them have"""
        self.say(f'## {title}', *([note] if note else []))
        for m in MODEL:
            D, k = self.set[COV, m], self.data.setdefault(keep, {}).setdefault(m, {})
            s = D.seeds(*arms) if len(D.ids) == SIZE[COV] and all(a in D.at for a in arms) else []
            self.say(f'**{MODEL[m]}**' + ('' if s else ': chưa đủ ô'))
            if s:
                self.means(D, [(a, s) for a in arms], k)
                self.gaps(D, 'Bản trước trừ bản sau', [(f'{NAME[a]} − {NAME[b]}', a, b, s) for a, b in pairs], k)
                yield k

    def fork(self):
        for _ in self.group('Chỉ rút token đầu theo luật gốc của mô hình, CoverageQA test (95 câu)', ['openfirst', 'opendet', 'fork', 'nocheck', 'det_post'], [('opendet', 'fork'), ('openfirst', 'fork'), ('openfirst', 'nocheck'), ('fork', 'det_post')], 'fork'):
            pass

    def two(self):
        for k in self.group('Token đầu được chọn sớm hay muộn, và phần sau có được viết theo nó không, CoverageQA test (95 câu)', ['when1', 'blind1', 'seen32', 'when32'], [('seen32', 'when1'), ('when32', 'seen32'), ('blind1', 'when1'), ('when32', 'when1')], 'two',
                            'Chọn đầu tiên: rút trên khung trống. Chọn sau cùng: rút khi 63 ô kia đã viết xong. Bản "viết lại" dùng gấp đôi số lượt tính nên chỉ để tìm nguyên nhân.'):
            v = k['gaps']['seen32-when1']['equal']
            k['tests'] = {'H-T': bool(v[2] < 0)}
            self.say(f"- H-T, chọn muộn vẫn mất đáp án dù phần sau được viết lại theo nó (#Ans ở cùng số lượt đúng, cận trên < 0): {self.verdict(v[2] < 0)}. {gap(v, '')}")

    # -- seconds
    def clock(self):
        rows = collections.defaultdict(list)
        for r in self.timing:
            rows[r['model'], r['arm']].append(r)
        self.say('## Thời gian: một tiến trình, chạy một mình trên card, câu dev trả lời ngắn')
        if not rows:
            return self.say('Chưa đo.')
        self.data['clock'] = {f'{m} {a}': dict(n=len(x), seconds=float(np.median([r['seconds'] for r in x])), sequences=float(np.mean([r['cost']['sequences'] for r in x]))) for (m, a), x in rows.items()}
        self.table(['Bản', 'Số câu', 'giây một câu (trung vị)', 'số chuỗi qua mô hình'], [[f"{MODEL[k.split()[0]]}, {NAME[k.split()[1]]}", str(v['n']), num(v['seconds'], ''), num(v['sequences'], '')] for k, v in self.data['clock'].items()])

    def here(self, *codes):
        """whether the table needs the section of these levels: one that an earlier run finished only if some of its cells are here"""
        return any(code(t) not in DONE.split() or any(self.count[d, m, a] for models, data, arms, _ in parts for d in data for m in models for a in arms.split()) for t, parts in LEVELS if code(t) in codes)

    def write(self):
        self.text = ['# Kết quả chạy xác nhận', '', f"Lập lúc {time.strftime('%d/%m/%Y %H:%M')}. Cách đọc đã khoá trước trong `PREREG_CONFIRM.md`. Trong ngoặc vuông: khoảng tin cậy 95%, bootstrap 20.000 lần theo câu, ghép cặp theo cùng câu và cùng seed."]
        gone = [c for c in DONE.split() if not self.here(c)]
        if gone:
            self.say(f"Không có trong bảng này vì đã chạy xong ở lượt trước: {', '.join(gone)}.")
        if self.here('B1', 'B1_ext'):
            self.cut(COV, 'Năm baseline với cùng mức cắt top-p 0,95, CoverageQA test (95 câu)')
        low = [('H-B2a-1, Recall@8 cao hơn (cận dưới > 0)', ('det_post', 'daedal', 'tlc_off32'), 'recall', 0), ('H-B2a-2, Acc không kém Det quá 3 điểm (cận dưới ≥ −3)', ('det_post',), 'acc', -3), ('H-B2a-3, Acc cao hơn EGI (cận dưới > 0)', ('egi_paper',), 'acc', 0)]
        if self.here('B2a'):
            self.fresh(NEWQ, '63 câu hỏi để dành', low, {n: (lambda i, out=out: i not in out) for n, out in ALIKE.items()})
        if self.here('S', 'S2'):
            self.sentence()
        if self.here('F'):
            self.fork()
        if self.here('T'):
            self.two()
        if self.here('M4'):
            self.asked()
        if self.here('M5'):
            self.parts(PART, '39 câu nêu sẵn phần mở đầu của đáp án', 4, ('H-M5a', 'H-M5b'))
        if self.here('M6'):
            self.heat()
        if self.here('M8'):
            self.cut(INF, 'TLC với cùng mức cắt top-p 0,95, InfChat test (50 prompt)')
        if self.here('B2c'):
            self.fresh(NEWO, '60 prompt mở để dành', [('H-B2c, SVP cao hơn (cận dưới > 0)', ('det_post', 'tlc_off32'), 'svp', 0)], {'chỉ các prompt chưa từng chạy': lambda i: i in FRESH})
        if self.here('M3'):
            self.one()
        self.clock()
        return '\n'.join(self.text) + '\n'


def ready(rows):
    """open-ended rows of a model that has its whole level: only these are scored"""
    n = collections.Counter((r['data'], r['model']) for r in rows)
    need = {NEWO: 480, INF: 100}
    return [dict(r, data=INF) for r in rows if r['data'] in need and n[r['data'], r['model']] >= need[r['data']]]


def main(out):
    out = Path(out)
    new = list({key(r): r for r in read(out / 'cells.jsonl') or read(out / 'cells_slim.jsonl.gz')}.values())
    load = lambda n: json.loads((out / n).read_text()) if (out / n).exists() else {}
    S, failed = load('sims.json'), load('failed.json')
    similar(ready(new), S, load('models.json').get('scorer'))
    (out / 'sims.json').write_text(json.dumps(S))
    old = Path(__file__).with_name('old_cells.jsonl.gz')
    T = Tables(new, read(old), S, read(out / 'timing.jsonl'))
    text = T.write()
    lost = [k for k in failed if k != 'models']
    late = sum('giờ đã đặt' in str(failed[k]) for k in lost)
    text += f'\n## Chỗ thiếu\n\n- Ô đã có: {len(new)}. Chưa chạy vì hết giờ: {late}. Ô lỗi: {len(lost) - late}.\n'
    (out / 'BANG_XAC_NHAN.md').write_text(text)
    (out / 'xac_nhan.json').write_text(json.dumps(T.data, ensure_ascii=False, indent=1))
    with gzip.open(out / 'cells_slim.jsonl.gz', 'wt') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in new)
    with tarfile.open(out / f'{out.resolve().name}.tar.gz', 'w:gz') as t:
        for p in (*(out / n for n in ('BANG_XAC_NHAN.md', 'xac_nhan.json', 'cells_slim.jsonl.gz', 'sims.json', 'timing.jsonl', 'check.jsonl', 'failed.json')), Path('xac_nhan.log'), Path('SHA256SUMS')):
            if p.exists():
                t.add(p, p.name)
    print(text)


if __name__ == '__main__':
    main(*sys.argv[1:2])

"""Tables and criteria T1-T6 of PREREG_BUDGET.md from the night's cells. Units are questions or prompts; every arm is first averaged over its seeds within a unit; intervals: 20,000 bootstrap samples of units.
usage: python -m experiments.reach_dev.pool.lfcode.night_tables folder [id ...]       ids: questions to leave out (NEAR: test questions whose content also occurs in the fitting questions); folder holds night_cells.jsonl.gz, night_sims.json, test_base.jsonl.gz, night_gate*.json"""
import collections, gzip, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.m3lf.analyze import acc, equal, grp, rec
from experiments.reach_dev.pool.m3lf.open_text import score

B = 20000
FULL = {'covtest': 95, 'inftest': 50}  # units of the two test sets
NEAR = ('covqa_016', 'covqa_018', 'covqa_019')  # period 4, lanthanides, actinides: same content as a development question in other words
CLOSED, OPEN = {'acc': acc, 'recall': rec, 'groups': grp}, ('svp', 'distinct', 'both_valid', 'distance', 'rep4', 'words')
NAME = {'budget': 'LFstart2 + mở đầu theo ngân sách (`budget`)', 'open': 'LFstart2 + mở đầu bản 1 (`open`)', 'lfstart2': 'LFstart2', 'm3': 'M3', 'egi_paper': 'EGI', 'tlc_off32': 'TLC', 'det': 'Det', 'det_post': 'Det xếp hạng sau top-p', 'lf_hnr': 'HNR'}


def interval(v, seed=0):
    v = np.asarray(v, float); I = np.random.default_rng(seed).integers(0, len(v), (B, len(v))); m = np.nanmean(v[I], 1); return float(np.nanmean(v)), *map(float, np.nanpercentile(m, [2.5, 97.5]))


def lines(path):
    """json objects of a (possibly concatenated) gz file, with or without line breaks between its parts"""
    text, dec, i = gzip.open(path, 'rt').read(), json.JSONDecoder(), 0
    while i < len(text):
        while i < len(text) and text[i].isspace(): i += 1
        if i == len(text): return
        r, i = dec.raw_decode(text, i); yield r


def finished(rows):
    """rows without the test arms that are still running: an arm counts only when it has every test question or prompt under both seeds"""
    have = collections.Counter((r.get('model'), r['data'], r['arm']) for r in {(r.get('model'), r['data'], r['arm'], r['seed'], r['id']): r for r in rows if r['data'] in FULL}.values()); part = {k for k, n in have.items() if n < 2 * FULL[k[1]]}
    for k in sorted(part, key=str): print('left out, not finished:', *k, have[k], 'cells')
    return [r for r in rows if (r.get('model'), r['data'], r['arm']) not in part]


def units(rows, f):
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows: out[r['arm']][r['id']].append(f(r))
    return out


def compare(D, subject, other, names, pair=None):
    """subject - other over the units both have; D[arm][unit] = list of dicts, one per seed"""
    ids = sorted(set(D[subject]) & set(D[other])); m = lambda a, q, n: np.nanmean([x[n] for x in D[a][q]]); out = {n: interval([m(subject, q, n) - m(other, q, n) for q in ids]) for n in names}
    if pair: out['equal-hit'] = interval([np.mean([pair(x['row'], y['row']) for x in D[subject][q] for y in D[other][q]]) for q in ids])
    return len(ids), out


fmt = lambda x, k=2: f'{x[0]:+.{k}f} [{x[1]:+.{k}f}, {x[2]:+.{k}f}]'


def partner():
    s = json.loads(Path('results/official_baselines_b200/phase_c/official_baselines_summary.json').read_text())['models']; return s


def report(folder, out=()):
    folder = Path(folder); new = [r for r in finished(list(lines(folder / 'night_cells.jsonl.gz'))) if r['id'] not in out]; S = json.loads((folder / 'night_sims.json').read_text()) if (folder / 'night_sims.json').exists() else {}
    base = [dict(r, model='llada', data='covtest', prompt_mode='chat_template') for r in lines(folder / 'test_base.jsonl.gz') if r['id'] not in out] if (folder / 'test_base.jsonl.gz').exists() else []
    closed = lambda r: dict(acc=acc(r), recall=rec(r), groups=grp(r), row=r)
    verdict = {}
    for model, tag in (('llada', ''), ('dream', '_dream')):
        gate = json.loads((folder / f'night_gate{tag}.json').read_text()) if (folder / f'night_gate{tag}.json').exists() else None
        print(f'\n# {model}: cổng trên 120 câu đã mở:', gate); T = {}
        cov = units([r for r in new if r.get('model') == model and r['data'] == 'covtest'] + [r for r in base if r['model'] == model], closed)
        inf = units([r for r in new if r.get('model') == model and r['data'] == 'inftest' and f"{r['folder']}|inftest|{r['arm']}|{r['seed']}|{r['id']}" in S], lambda r: score(r['texts'], S[f"{r['folder']}|inftest|{r['arm']}|{r['seed']}|{r['id']}"]))
        P = partner()[model]
        print('| Phương pháp | câu × seed | Acc | Recall@8 | đáp án đúng khác nhau | prompt × seed | SVP | Distinct-K | lặp 4-gram |\n|---|---|---|---|---|---|---|---|---|')
        order = [a for a in ('budget', 'open', 'lfstart2', 'm3', 'egi_paper', 'tlc_off32', 'det', 'det_post', 'lf_hnr') if a in cov or a in inf]; mean = lambda D, a, n: np.nanmean([np.nanmean([x[n] for x in u]) for u in D[a].values()])
        size = lambda D, a: f'{len(D[a])} × {np.mean([len(u) for u in D[a].values()]):.1f}' if a in D else '–'
        for a in order:
            c = f"{mean(cov, a, 'acc'):.2f} | {mean(cov, a, 'recall'):.2f} | {mean(cov, a, 'groups'):.2f}" if a in cov else '– | – | –'; i = f"{mean(inf, a, 'svp'):.4f} | {mean(inf, a, 'distinct'):.2f} | {mean(inf, a, 'rep4'):.4f}" if a in inf else '– | – | –'
            print(f'| {NAME[a]} | {size(cov, a)} | {c} | {size(inf, a)} | {i} |')
        for a, p in P.items(): print(f"| {a} (bảng của partner) | 95 × 2 | {100 * p['cov_acc']:.2f} | {100 * p['cov_recall']:.2f} | {p['cov_groups']:.2f} | 50 × 2 | {p['inf_svp']:.4f} | {p['inf_dk_greedy']:.2f} | {p['inf_rep4']:.4f} |")
        for s in ('budget', 'open'):
            if s in cov:
                print(f'\n{s} trừ từng phương pháp, CoverageQA test'); C = {}
                for o in order:
                    if o != s and o in cov:
                        n, C[o] = compare(cov, s, o, CLOSED, equal); print(f'- {o} ({n} câu): Acc {fmt(C[o]["acc"])}, Recall {fmt(C[o]["recall"])}, đáp án {fmt(C[o]["groups"])}, cùng số lượt đúng {fmt(C[o]["equal-hit"])}')
                own = [o for o in ('egi_paper', 'm3', 'tlc_off32', 'det') if o in C]; T[s, 'T1'] = bool(own) and all(C[o]['recall'][1] > 0 for o in own); T[s, 'T2'] = all(C[o]['acc'][1] >= -3 for o in ('m3', 'det') if o in C); T[s, 'T3'] = 'egi_paper' in C and C['egi_paper']['acc'][1] > 0
            if s in inf:
                print(f'\n{s} trừ từng phương pháp, InfChat test'); C = {}
                for o in order:
                    if o != s and o in inf:
                        n, C[o] = compare(inf, s, o, OPEN); print(f'- {o} ({n} prompt): SVP {fmt(C[o]["svp"], 4)}, Distinct-K {fmt(C[o]["distinct"])}, cặp hợp lệ {fmt(C[o]["both_valid"], 3)}, độ dài {fmt(C[o]["words"], 1)}')
                own = [o for o in ('egi_paper', 'm3') if o in C]; T[s, 'T4'] = bool(own) and all(C[o]['svp'][1] > 0 for o in own); T[s, 'T6'] = bool(mean(inf, s, 'rep4') < .02)
            if s in cov and s in inf: T[s, 'T5'] = all(mean(cov, s, 'recall') > 100 * p['cov_recall'] and mean(inf, s, 'svp') > p['inf_svp'] for p in P.values())
        main = 'budget' if gate is None or gate['passed'] else 'open'; verdict[model] = {f'{s} {t}': v for (s, t), v in sorted(T.items())}; print(f'\nTiêu chí ({model}, bản chính {main}):', verdict[model])
    return verdict


if __name__ == '__main__':
    report(sys.argv[1], NEAR if sys.argv[2:] == ['NEAR'] else sys.argv[2:])

"""Writes the three data files of the final run. Runs on the author's computer only, from the project root: PYTHONPATH=. python -m experiments.reach_dev.pool.next.final.data

questions.jsonl   what the programs with a model read: set, id, question; for `qp` and `pairs` the passages, for `pairs` the token b of the pair in both vocabularies. No accepted answer
gold.json         the accepted answers, for score.py alone
stored.jsonl.gz   drafts of earlier runs, as the number of the accepted answer that each draft gives (null: wrong). They are not written again, only compared with"""
import collections, gzip, hashlib, json, re
from pathlib import Path
from src.metrics.knowledge import normalize_text
from experiments.reach_dev.pool.confirm import arms as confirm
from experiments.reach_dev.pool.confirm.plan import SAY, TAIL
from experiments.reach_dev.pool.lfcode.run_night import load
from experiments.reach_dev.pool.next.final.score import Gold
from experiments.reach_dev.pool.next.rift.dataset import datasets
from experiments.reach_dev.pool.qampari.plan import ASK, FILE
from experiments.reach_dev.pool.scout_run import order
from experiments.reach_dev.pool.scout_run.passages import passages
HERE, P = Path(__file__).parent, Path('experiments/reach_dev/pool')
SDAR = Path('acl2027_paper/ket_qua_b200/ket_qua_block_cells.jsonl')
lines = lambda p: [json.loads(l) for l in (gzip.open(p, 'rt') if str(p).endswith('.gz') else open(p, encoding='utf-8')) if l.strip()]


def main():
    Q, G = [], {}; rows = lambda s, items: (Q.extend(dict(set=s, **q) for q, _ in items), G.setdefault(s, {}).update({q['id']: g for q, g in items})); short = lambda t: f"{t.strip()} {ASK}"
    D = datasets(); cov = D['covtest']; raw = {r['qid']: r for r in lines('data/raw/qampari/test/test_data.jsonl')}; assert len(D['Q']) == 496 and len(cov) == 95
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']; frozen = {r['id']: r for r in lines('data/frozen/coverageqa.jsonl')}; alias = lambda r: {normalize_text(str(a)) for g in r['answers'] for a in g} - {''}
    dev = [alias(frozen[i]) for k in ('dev_touched', 'val_unseen') for i in split[k]]; near = {r['id']: max(len(alias(r) & d) / len(alias(r) | d) for d in dev) for r in cov}; assert len(dev) == 50 and sum(v >= .4 for v in near.values()) == 46
    rows('covtest', [(dict(id=r['id'], question=r['question']), dict(answers=r['answers'], category=r['category'], near=near[r['id']] >= .4)) for r in cov])
    rows('q', [(dict(id=r['id'], question=short(r['question'])), dict(answers=r['answers'])) for r in D['Q']])
    docs = {r['id']: [dict(pid=d['pid'], text=d['text']) for d in passages(raw[r['id']], r['id'], r['answers'])] for r in D['Q']}; assert all(len(docs[r["id"]]) == min(5, len(r["answers"])) for r in D["Q"])
    rows('qp', [(dict(id=r['id'], question=short(r['question']), evidence=docs[r['id']]), dict(answers=r['answers'])) for r in D['Q']])
    for s in ('simple', 'shared'): rows(s, [(dict(id=r['id'], question=short(r['question'])), dict(answers=r['answers'])) for r in lines(FILE) if r[s]])
    E = []
    for p, two in order.pairs().items():
        for late, r in enumerate(two): E.append((dict(id=r['id'], question=short(r['question']), evidence=[dict(pid=d['pid'], text=d['text']) for d in r['evidence']], b=dict(llada=int(r['j_L']), dream=int(r['j_D']))), dict(answers=r['answers'], pair=p, late=bool(late))))
    rows('pairs', E); one = confirm.one_answer(); rows('popqa', [(dict(id=r['id'], question=r['question']), dict(answers=r['answers'])) for r in one])
    rows('sentence', [(dict(id=r['id'], question=r['question'].replace(TAIL, SAY)), dict(answers=r['answers'], category=r['category'])) for r in cov]); assert all(SAY in q['question'] for q in Q if q['set'] == 'sentence')
    rows('inftest', [(dict(id=r['id'], query=r['query']), {}) for r in D['inftest']])
    dev = sorted((r for r in lines(P / 'next/questions_dev.jsonl') if r['half'] == 'A'), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:24]; rows('clock', [(dict(id=r['id'], question=short(r['question'])), {}) for r in dev])  # development questions, only to measure seconds
    assert len({(q['set'], q['id']) for q in Q}) == len(Q) and not any('answers' in q for q in Q)

    # ---- drafts that exist already
    S, known = {}, collections.defaultdict(dict)
    mark = Gold(G)  # the same rules as for the new drafts
    def put(s, m, a, seed, i, texts, **more):
        if i in G[s]: S[s, m, a, seed, i] = dict(set=s, model=m, arm=a, seed=seed, id=i, hits=[mark(s, i, t) for t in texts], **more)
    arms = 'det_post egi_paper daedal tct tlc_off32 eoser taps srd openfirst lead beta0 nocheck ar06 ar10'.split()
    for r in lines(P / 'lfcode/night/b200/gop/cells_slim.jsonl.gz'):
        if r['data'] == 'covtest' and r['arm'] in arms: put('covtest', r['model'], r['arm'], r['seed'], r['id'], r['texts'])
    for r in lines('experiments/reach_dev/colab_runs/vi_tri_20261227/ket_qua_vi_tri/cells.jsonl'):
        if r['data'] == 'covtest' and r['arm'] == 'egi_check': put('covtest', r['model'], 'egi_check', r['seed'], r['id'], r['texts'])
    for r in lines(P / 'confirm/ket_qua_b200_2026-12-28/cells.jsonl'):
        if r['data'] == 'popqa': put('popqa', r['model'], r['arm'], r['seed'], r['id'], r['texts'])
        if r['data'] == 'covtest' and r['arm'] == 'ask_list':
            put('covtest', r['model'], 'ask_list', r['seed'], r['id'], r['texts'])
            if r['seed'] == 404: known[r['id']][r['model']] = r['lists']  # what the model wrote; the run only checks these texts
    for r in lines(P / 'scout_run/ket_qua_1card_2026-12-29/cells.jsonl'):
        if r['data'] == 'covsentence' and r['arm'] in ('det_post', 'egi_paper', 'egi_check', 'openfirst'): put('sentence', r['model'], r['arm'], r['seed'], r['id'], r['texts'])
        if r['data'] == 'E':
            if r['arm'] in ('det_post', 'egi_paper', 'egi_check', 'lead'):
                step = {}
                if r['arm'] == 'det_post': step['steps'] = [[o[k] - min(o) + 1 for o in r['order']] for k in (0, r['j'] - 1)]  # when confidence order writes token 1 and token b
                put('pairs', r['model'], r['arm'], r['seed'], r['id'], r['texts'], **step)
            if r['arm'] == 'scout': put('pairs', r['model'], 'openfirst', r['seed'], r['id'], (r['fixed'] if r.get('fixed') else r)['texts'])
    for f in ('partner_llada_base_cells', 'partner_ar_cells'):
        for r in lines(f'acl2027_paper/tools/viet_lai/{f}.jsonl.gz'):
            if r['arm'] in ('det_post', 'openfirst', 'ar_openfirst'): put('covtest', r['model'], r['arm'].replace('ar_openfirst', 'openfirst'), r['seed'], r['id'], r['texts'])
    for r in lines('experiments/reach_dev/colab_runs/llada2_mini_20261229/a0505-310/cells.jsonl.gz'):
        if r['data'] == 'covtest' and r['seed'] == 505: put('covtest', 'mini', dict(llada2_det='det_post', llada2_openfirst='openfirst', llada2_ord20='ord20')[r['arm']], 505, r['id'], r['texts'])
    for r in lines(SDAR):
        if r['model'] == 'sdar' and r['data'] == 'covtest': put('covtest', 'sdar', dict(det='det_post', scout='openfirst').get(r['arm'], r['arm']), r['seed'], r['id'], r['texts'])
    for r in lines(P / 'lfcode/night/first_tables.jsonl.gz'):  # SCOUT's own complete answers with their chances: drawn directly, without decoding
        if r['data'] == 'covtest' and r['arm'] == 'openfirst' and r['kind'] == 'closed': S['covtest', r['model'], 'direct', 0, r['id']] = dict(set='covtest', model=r['model'], arm='direct', seed=0, id=r['id'], hits=[mark('covtest', r['id'], t) for t in r['said']], w=r['w'])
    for q in Q:
        if q['set'] == 'covtest': q['lists'] = known[q['id']]; assert len(q['lists']) == 2
    count = collections.Counter((s, m, a, seed) for s, m, a, seed, _ in S)
    for k, n in sorted(count.items(), key=str):
        if n != len(G[k[0]]): print('not all questions:', k, n)
    write = lambda n, R: Path(HERE / n).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in R), encoding='utf-8')
    write('questions.jsonl', Q); (HERE / 'gold.json').write_text(json.dumps(G, ensure_ascii=False), encoding='utf-8')
    with open(HERE / 'stored.jsonl.gz', 'wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z: z.write(''.join(json.dumps(r) + '\n' for r in S.values()).encode())
    print(collections.Counter(q['set'] for q in Q), '| stored cells', len(S), '| median accepted answers of q', sorted(len(g['answers']) for g in G['q'].values())[248])


if __name__ == '__main__': main()

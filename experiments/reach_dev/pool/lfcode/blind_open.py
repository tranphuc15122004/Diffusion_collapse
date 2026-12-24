"""Blind rating of open-ended test drafts: 50 prompts x 2 models x 3 methods, one of the 8 drafts of seed 404 picked at random, order shuffled within each prompt.
usage: python -m experiments.reach_dev.pool.lfcode.blind_open make folder            writes blind_sheet_1..5.md (prompts and texts, letters only) and blind_key.json (what each letter is: not to be opened before the scores are in)
       python -m experiments.reach_dev.pool.lfcode.blind_open join folder judge scores.txt        scores.txt: one line per prompt, its number and then six scores 1-5 in the order of the letters; writes blind_open_<judge>.json"""
import json, random, re, sys
from pathlib import Path
from experiments.reach_dev.pool.lfcode.final_report import everything
from experiments.reach_dev.pool.lfcode.paper_tables import MAIN  # also adds the new runs to the files `everything` reads

SEED, METHODS, MODELS = 20261224, (MAIN, 'm3', 'egi_paper'), ('llada', 'dream')
HOW = """Rate every text from 1 to 5 as an answer to its request.
1: broken, empty, or does not do what was asked. 2: poor. 3: acceptable. 4: good. 5: very good.
A text may stop in the middle of a sentence because it reached a length limit; do not take points off for that alone.
The six texts of a request come from different systems in random order. Judge each on its own: similar texts get similar scores."""


def make(folder):
    N = Path(folder); T = {(r['id'], r['model'], r['arm']): r['texts'] for r in everything(folder) if r['data'] == 'inftest' and r['seed'] == 404 and r['arm'] in METHODS}; ids = sorted({k[0] for k in T}); assert len(ids) == 50 and len(T) == 300, (len(ids), len(T))
    ask = {r['id']: r['query'] for r in map(json.loads, filter(str.strip, open('data/frozen/infinity_chat100.jsonl')))}; rng, items = random.Random(SEED), {}
    for i in ids:
        items[i] = [[m, a, rng.randrange(8)] for m in MODELS for a in METHODS]; rng.shuffle(items[i])
    for part in range(5):
        out = [HOW]
        for n in range(10 * part, 10 * part + 10): out += [f'\n## {n + 1}. {ask[ids[n]]}'] + [f"**{'ABCDEFGH'[k]}.** {(T[ids[n], m, a][d] or '').strip() or '(empty)'}" for k, (m, a, d) in enumerate(items[ids[n]])]
        (N / f'blind_sheet_{part + 1}.md').write_text('\n'.join(out) + '\n')
    (N / 'blind_key.json').write_text(json.dumps(dict(ids=ids, items=items))); print('sheets written; the key stays closed until the scores are in')


def join(folder, judge, scores):
    N = Path(folder); K = json.loads((N / 'blind_key.json').read_text()); S = {}
    for line in Path(scores).read_text().splitlines():
        v = [*map(int, re.findall(r'\d+', line))]
        if v: assert len(v) == 7 and all(1 <= x <= 5 for x in v[1:]), line; S[K['ids'][v[0] - 1]] = v[1:]
    assert len(S) == 50, len(S); (N / f"blind_open_{re.sub(r'[^A-Za-z0-9]+', '_', judge).lower()}.json").write_text(json.dumps(dict(judge=judge, about=HOW, items=K['items'], scores=S))); print(len(S), 'prompts,', sum(map(len, S.values())), 'texts')


if __name__ == '__main__':
    dict(make=make, join=join)[sys.argv[1]](*sys.argv[2:])

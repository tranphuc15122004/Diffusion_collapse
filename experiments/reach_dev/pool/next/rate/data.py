"""Collects the long drafts of the nine decoders in the main table (LLaDA and Dream, 50 Infinity-Chat prompts, five seeds, eight drafts) without writing any of them again.
texts.jsonl   what the judges get: a number, the request, the text. Equal texts for one request stand once. Sorted by length
key.json.gz   which decoder, model, seed and draft has which number. It stays on this machine and is not in the package
usage, from the project root: PYTHONPATH=$PWD python -m experiments.reach_dev.pool.next.rate.data RESULT_FOLDER_OF_TWIG"""
import collections, gzip, json, random, sys
from pathlib import Path
HERE = Path(__file__).parent; POOL = HERE.parents[1]
ARMS, MODELS, SEEDS = 'det_post eoser srd taps tct daedal tlc_off32 egi_paper'.split(), ('llada', 'dream'), (404, 505, 606, 707, 808)


def drafts(folder):
    D = {}
    with gzip.open(POOL / 'lfcode/night/b200/gop/cells_slim.jsonl.gz', 'rt') as f:
        for r in map(json.loads, f):
            if r['data'] == 'inftest' and r['model'] in MODELS and r['arm'] in ARMS: k = (r['model'], r['arm'], r['seed'], r['id']); assert k not in D or D[k] == r['texts'], k; D[k] = r['texts']
    with open(Path(folder) / 'cells.jsonl') as f:
        for r in map(json.loads, f):
            if r['data'] == 'inftest' and r['model'] in MODELS and r['arm'] == 'twig': D.update({(r['model'], 'twig', int(s), r['id']): t for s, t in r['drafts'].items()})
    n = collections.Counter(k[:2] for k in D); assert all(n[m, a] == (50 if a == 'srd' else 250) for m in MODELS for a in (*ARMS, 'twig')) and len(n) == 18, n
    assert all(len(v) == 8 for v in D.values()); return D


def main(folder):
    D = drafts(folder); ask = {r['id']: r['query'] for r in map(json.loads, filter(str.strip, open('data/frozen/infinity_chat100.jsonl')))}
    pairs = sorted({(k[3], (t or '').strip()) for k, v in D.items() for t in v}); random.Random(20261230).shuffle(pairs); pairs.sort(key=lambda p: (len(ask[p[0]]) + len(p[1])) // 40)  # length in steps, so the order says nothing else
    number = {p: f't{k:05d}' for k, p in enumerate(pairs)}
    (HERE / 'texts.jsonl').write_text(''.join(json.dumps(dict(id=number[p], query=ask[p[0]], text=p[1]), ensure_ascii=False) + '\n' for p in pairs), encoding='utf-8')
    with gzip.open(HERE / 'key.json.gz', 'wt') as f: json.dump({'|'.join(map(str, k)): [number[k[3], (t or '').strip()] for t in v] for k, v in sorted(D.items())}, f)
    print(len(D), 'batches,', sum(map(len, D.values())), 'drafts,', len(pairs), 'different texts')


if __name__ == '__main__': main(sys.argv[1])

"""Development questions that do not resemble any test question. The test file is read for this comparison only; nothing of it is printed or kept, except which development questions must go.
A development question is dropped if a CoverageQA test question shares at least .20 of the joint alias set (Jaccard, half the paper's audit threshold), or a quarter of either answer list, or .5 of the content words of the question.
usage, from the project root: ~/bienkieu_env/bin/python experiments/reach_dev/pool/next/clean.py"""
import json, re, gzip, tarfile
from pathlib import Path
norm = lambda t: ' '.join(re.sub(r'[^\w\s]', ' ', (t or '').lower()).split())
STOP = set('a an the of in on at to for and or is are was were that which who whom whose what name one with by from as has have had been be it its their there this only provide answer without explanation punctuation give any some'.split())
def flat(a):
    if isinstance(a, str): return [a]
    return [y for x in (a.values() if isinstance(a, dict) else a) for y in flat(x)]
rows = [json.loads(l) for l in open('data/frozen/coverageqa.jsonl')]
tar = tarfile.open('experiments/reach_dev/pool/lfcode/night/nhap_2026-12-24.tgz'); f = next(n for n in tar.getnames() if Path(n).name == 'check_probe.gz')
dev = {r['id'] for r in map(json.loads, gzip.open(tar.extractfile(f), 'rt')) if r['data'] == 'dev50'}
A = {r['id']: {norm(x) for x in flat(r['answers'])} - {''} for r in rows}; W = {r['id']: set(norm(r['question']).split()) - STOP for r in rows}
D, T = [r for r in rows if r['id'] in dev], [r for r in rows if r['id'] not in dev]
G = {r['id']: [{norm(y) for y in flat(g)} for g in (r['answers'].values() if isinstance(r['answers'], dict) else r['answers'])] for r in rows}
def close(d, t):
    a, b = A[d], A[t]; j = len(a & b) / len(a | b); part = max(sum(bool(g & b) for g in G[d]) / len(G[d]), sum(bool(g & a) for g in G[t]) / len(G[t])); w = len(W[d] & W[t]) / max(1, len(W[d] | W[t]))
    return j, part, w
S = {d['id']: [max(v) for v in zip(*(close(d['id'], t['id']) for t in T))] for d in D}
if __name__ == '__main__':
    print('dev', len(D), 'test', len(T))
    print('dropped by the paper threshold .40 alone:', sum(s[0] >= .4 for s in S.values()), '| by .20:', sum(s[0] >= .2 for s in S.values()), '| a quarter of a list shared:', sum(s[1] >= .25 for s in S.values()), '| wording .5:', sum(s[2] >= .5 for s in S.values()))
    keep = sorted(d for d, s in S.items() if s[0] < .2 and s[1] < .25 and s[2] < .5); print('clean development questions left:', len(keep))
    lite = sorted(d for d, s in S.items() if s[0] < .4 and s[2] < .65); print('left by the paper thresholds (.40 answers, .65 wording):', len(lite))
    json.dump(dict(clean=keep, lite=lite), open('experiments/reach_dev/pool/next/clean_dev.json', 'w'))
    c = {}
    for d in D: c.setdefault(d['category'], [0, 0]); c[d['category']][0] += 1; c[d['category']][1] += d['id'] in keep
    print('category: all / clean', {k: tuple(v) for k, v in sorted(c.items())})

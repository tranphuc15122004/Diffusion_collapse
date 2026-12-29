"""where else would the rule act? Base models, PopQA and the sets of the confirm run whose tables are stored. Counts only"""
import collections, gzip, json, sys
sys.path.insert(0, 'experiments/reach_dev/pool/scout_run/kiem')
import tim_cho as T
seen, near = {}, []
for f in (T.FILES[0], 'experiments/reach_dev/pool/confirm/ket_qua_b200_2026-12-28/cells_slim.jsonl.gz'):
    for r in map(json.loads, gzip.open(f, 'rt')):
        if r['arm'] == 'openfirst' and 'options' in r and r['data'] not in ('newq2rest', 'newopen'):
            k = (r['data'], r['model']); d = seen.setdefault(k, {})
            if r['id'] not in d:
                d[r['id']] = (r['kind'], T.moves(r, T.content)); o = r['options']
                if r['kind'] == 'closed':
                    m = collections.Counter()
                    for t, w in zip(o['said'], o['w']): m[T.content(t)] += w
                    if .93 < max(m.values()) < .97: near.append((k, r['id'], round(max(m.values()), 3)))
for k, d in sorted(seen.items()): print(k, len(d), 'questions |', dict(collections.Counter(v[0] for v in d.values())), '| moves on:', sum(v[1] for v in d.values()))
print('close to the limit of .95:', near)

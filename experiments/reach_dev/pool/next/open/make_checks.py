"""checks_dev.jsonl: the development questions whose stored tree holds a right answer (every law scores zero on the others), with the finished answers of the tree. No label goes into the file."""
import json
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.open.score_short import OLD
Q = {q['id']: q['question'] for q in map(json.loads, open('experiments/reach_dev/pool/next/questions_dev.jsonl'))}; n = {}
with open('experiments/reach_dev/pool/next/open/checks_dev.jsonl', 'w') as f:
    for r in OLD:
        C.open_half(r['data']); say = list(dict.fromkeys(r['say'][j].rstrip('.') for j, *_ in r['trees']['left']))
        if r['id'] in C.GOLD and r['id'] in Q and any(int(C.right(r['id'], t)) >= 0 for t in say): f.write(json.dumps(dict(model=r['model'], id=r['id'], question=Q[r['id']], say=say), ensure_ascii=False) + '\n'); n[r['model']] = n.get(r['model'], 0) + 1
print(n)

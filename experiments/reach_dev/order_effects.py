"""Distinguish differences on the full canvas, visible prefix and final QA answer."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
from .diagnostics import ARMS,boundary

def compare(data, left, right):
    buckets = Counter()
    examples = []
    for (pid,seed),batch in sorted(data.items()):
        a,b = batch[left],batch[right]
        for i,(x,y) in enumerate(zip(a['order'],b['order'])):
            stop_a = boundary(a['ids'][i])
            stop_b = boundary(b['ids'][i])
            diff = [j for j in range(64) if x[j]!=y[j]]
            buckets['draws']+=1
            changed_text = a['texts'][i]!=b['texts'][i]
            changed_group = a['groups'][i]!=b['groups'][i]
            buckets['changed_text']+=changed_text
            buckets['changed_group']+=changed_group
            buckets['changed_stop']+=stop_a!=stop_b
            if not diff:
                buckets['same_order']+=1
                buckets['text_changed_same_order']+=changed_text
                continue
            buckets['changed_order']+=1
            first = min(min(x[j],y[j]) for j in diff)
            diff0 = [j for j in diff if min(x[j],y[j])==first]
            # Final STOPs are outcomes, so these are descriptive partitions only.
            buckets['first_t'+str(first-1)]+=1
            kind = ('prefix' if min(diff0)<min(stop_a,stop_b) else
                    'both_after_stop' if min(diff0)>max(stop_a,stop_b) else 'boundary_or_mixed')
            buckets['initial_'+kind]+=1
            buckets['text_changed_'+kind]+=changed_text
            buckets['group_changed_'+kind]+=changed_group
            buckets['all_differences_after_both_stops']+=min(diff)>max(stop_a,stop_b)
            buckets['any_order_diff_before_both_stops']+=min(diff)<min(stop_a,stop_b)
            buckets['position0_diff']+=x[0]!=y[0]
            if changed_group:
                examples.append(dict(prompt=pid,seed=seed,draw=i,first=first-1,slots=diff0,
                                stops=[stop_a,stop_b],text=[a['texts'][i],b['texts'][i]],
                                groups=[a['groups'][i],b['groups'][i]]))
    return dict(counts=dict(buckets),examples=examples)

if __name__=='__main__':
    data={}
    for p in sorted(Path('cells').glob('*.json')):
        r=json.loads(p.read_text())
        data.setdefault((r['id'],r['seed']),{})[r['arm']]=r
    data={k:d for k,d in data.items() if set(d)==set(ARMS)}
    result={}
    for left,right in [('pac','risk'),('v2','risk'),('pac','current'),('pac','v2'),('pac','det')]:
        result[left+'-'+right]=compare(data,left,right)
        print(left,right,result[left+'-'+right]['counts'])
    Path('order_effects.json').write_text(json.dumps(result,indent=2))

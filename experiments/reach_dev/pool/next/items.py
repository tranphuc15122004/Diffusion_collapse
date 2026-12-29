import gzip, json, tarfile
from pathlib import Path
tar = tarfile.open('experiments/reach_dev/pool/lfcode/night/nhap_2026-12-24.tgz'); names = {Path(n).name: n for n in tar.getnames()}
gold = {r['id']: r for r in map(json.loads, open('data/frozen/coverageqa.jsonl'))}
with open('experiments/reach_dev/pool/next/items.jsonl', 'w') as out:
    for m, f in (('llada', 'check_probe.gz'), ('dream', 'check_probe_dream.gz')):
        for r in map(json.loads, gzip.open(tar.extractfile(names[f]), 'rt')):
            if r['data'] != 'dev50': continue
            g = gold[r['id']]; q = g.get('question') or g.get('prompt') or g['input']
            out.write(json.dumps(dict(model=m, id=r['id'], q=q, say=[(o['text'] or '').strip().rstrip('.') or '-' for o in r['options'][:16]])) + '\n')

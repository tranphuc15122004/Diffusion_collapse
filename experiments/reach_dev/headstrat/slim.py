"""Reduce cell JSONs to the fields analyze.py needs (saves network)."""
import json, sys
from pathlib import Path


def slim_rows(dirs):
    for d in dirs:
        for f in sorted(Path(d).glob('*_covqa_*.json')):
            r = json.loads(f.read_text())
            yield json.dumps({**{k: r[k] for k in ('seed', 'id', 'arm', 'split', 'groups', 'gold_count')},
                              'ids': [x[:1] for x in r['ids']], 'order': [o[:1] for o in r['order']]})


if __name__ == '__main__':
    print('\n'.join(slim_rows(sys.argv[1:])))

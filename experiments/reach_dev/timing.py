"""Historical DEV diagnostics. Visible here means strictly before first stop, incl. format."""
import json
from pathlib import Path
import numpy as np

ids = json.loads(Path('configs/split_manifest.json').read_text())['splits']['infinity_chat100']['dev_touched']
for arch in ('dream', 'llada'):
    root = Path('results/phase_b_half')/f'half_{arch}_entropy_default'
    meta = json.loads((root/'run_meta.json').read_text())
    counts = []
    for pid in ids:
        with np.load(root/'trajectories'/f'{pid}.npz') as x:
            for tokens, steps in zip(x['gen_ids'], x['unmask_steps']):
                stop = np.isin(tokens, meta['stop_token_ids'])
                length = int(np.argmax(stop)) if stop.any() else len(stop)
                first = int(steps[:length].min()) if length else None
                boundary = int(steps[stop].min()) if stop.any() else None
                counts.append([length == 0, first == 1, first is not None and first <= 16,
                               boundary == 1, boundary is not None and boundary <= 16,
                               first is not None and boundary is not None and boundary < first])
    print(json.dumps(dict(arch=arch, n=len(counts), **dict(zip(
        ['no_prefix','prefix_at_1','prefix_by_16','stop_at_1','stop_by_16','stop_before_prefix'],
        np.sum(counts,axis=0).tolist())))))

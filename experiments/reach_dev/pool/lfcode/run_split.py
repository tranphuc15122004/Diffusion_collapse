"""Runs the split opening (split.py) next to the reference arms. One process per card, model kept loaded (m3lf/run_many.py). Finished cells are skipped.
usage: python -u -m experiments.reach_dev.pool.lfcode.run_split plan part parts      plans: PLANS below"""
import hashlib, sys
from pathlib import Path
from unittest.mock import patch
import torch
from experiments.reach_dev.pool.lfcode.split import ARMS, Check, Split
from experiments.reach_dev.pool.m3lf import policy, run, run_base, run_many, run_ref

O = '--data infchat --prompt chat_template --seeds 101 202'
DEV = [('lfcode_dev', O + ' --arms split codes --split dev_touched'), ('lfcode_forced', '--data newq --prompt unified_fewshot --seeds 1 2 --arms split'),
       ('lfcode_forced', '--data newq --prompt chat_template --seeds 1 2 --arms split'), ('lfcode_dev', O + ' --arms split_one split_nocheck --split dev_touched')]
PLANS = {'dev': DEV + run_base.m.STAGES, 'smoke': [('lfcode_smoke', O + ' --arms split codes --split dev_touched --limit 2'), ('lfcode_smoke', '--data newq --prompt chat_template --seeds 1 --arms split lfstart2 --limit 4')]}
plain, load = run_ref.generate, run.load


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm not in ARMS:
        return plain(model, tok, proto, table, seen, item, seed, arm, data, mode)
    opening, power, check, codes = ARMS[arm]
    g = torch.Generator(device=model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big'))
    check = Check(model, tok, item.get('question') or item['query'], seen) if check else None
    s = Split(seen, g, check, opening, power, codes)
    with patch.object(policy, 'lfstart2', lambda: s):
        row = plain(model, tok, proto, table, seen, item, seed, 'lfstart2', data, mode)
    return dict(row, arm=arm, forks=s.forks, bits=[round(b, 2) for b in s.bits], check_rows=check.rows if check else 0)


def forced(mode):
    """New questions whose first token is certain on the empty canvas (probe1.npz)."""
    import numpy as np
    z = np.load(Path(__file__).parent / 'probe1.npz')
    keep = {k.split('|')[2] for k in z.files if k.startswith(f'newq|{mode}|') and k.endswith('|forced') and len(z[k])}
    return lambda data: [r for r in load(data) if r['id'] in keep]


if __name__ == '__main__':
    run_ref.generate, run.ARMS = generate, [*run.ARMS, *ARMS]
    main = run.main

    def staged(argv, **kw):
        run.load = forced(argv[argv.index('--prompt') + 1]) if argv[0] == 'lfcode_forced' else load
        return main(argv, **kw)
    run.main, run_many.STAGES = staged, PLANS[sys.argv[1]]
    run_many.main(*sys.argv[2:4])

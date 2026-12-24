"""usage: python final_check.py llada|dream     compares the one-question runs of run_final.py; ends with an error when a control arm does not give the drafts it must give. Prints no scores."""
import json, sys
from pathlib import Path
D = Path('final_check' + ('_dream' if sys.argv[1] == 'dream' else ''))
R = {(r['data'], r['arm']): r for r in (json.loads(p.read_text()) for p in D.glob('*.json'))}; print(D, len(R), 'cells:', sorted(R))
want = [('newq2', a) for a in ('hand', 'gold', 'log_det')] + [('infchat', a) for a in ('sr', 'sr_lf0', 'lfstart2')]
assert not [k for k in want if k not in R], [k for k in want if k not in R]
assert R['infchat', 'sr_lf0']['ids'] == R['infchat', 'lfstart2']['ids'], 'strength 0 is not LFstart2'
assert R['infchat', 'sr']['ids'] != R['infchat', 'lfstart2']['ids'] and R['infchat', 'sr']['moved'] > 0, 'the penalty does nothing'
assert len(R['newq2', 'log_det']['first']) == 32 and R['newq2', 'hand']['first'] and R['newq2', 'gold']['first'], 'the first-token log is not complete'
print('CHECK OK')

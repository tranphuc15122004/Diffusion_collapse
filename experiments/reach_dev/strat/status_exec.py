import os, subprocess
from pathlib import Path
base = Path('/content/pac18/strat_cells'); base.mkdir(parents=True, exist_ok=True)
subprocess.run('tar -czf /content/cells.tgz -C /content/pac18 strat_cells -C /content strat.log', shell=True)
alive = subprocess.run(['pgrep', '-f', 'strat.run|pip install'], capture_output=True).returncode == 0
state = 'DONE' if (base / 'complete').exists() else 'RUNNING' if alive else 'DEAD'
print('STATE', state, len(list(base.glob('*_covqa_*.json'))))
if state == 'DEAD':
    print(open('/content/strat.log').read()[-1500:])

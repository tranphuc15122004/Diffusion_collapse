from pathlib import Path
import os,json
run=Path('/content/pac18/timed18')
drive=Path('/content/drive/MyDrive/Diffusion_collapse/llada_timed_20261218')
print('PID', (run/'pid').read_text(),'alive',Path('/proc/'+(run/'pid').read_text()).exists())
print('cells',len(list((run/'cells').glob('*.json'))),'drive',drive.is_dir(),len(list((drive/'cells').glob('*.json'))))
print((run/'job.log').read_text(errors='replace')[-550:])
if (run/'report.json').exists():
    result=json.loads((run/'report.json').read_text())
    print('matched',result['n'])
    for name,arm in result['arms'].items():
        if name in ('decline','first1','first4','rcd05','risk','v2','pac','det'):
            print(name,*[round(arm['metrics'][k]['mean'],5) for k in ('accuracy','recall8','correct_groups','active')])

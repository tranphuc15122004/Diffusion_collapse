from pathlib import Path
import json
base=Path('/content/pac18')
dest=Path('/content/drive/MyDrive/Diffusion_collapse/llada_methods_20261218')
for stage in ('timed18','sweep18'):
    run=base/stage
    print(stage, (run/'progress.json').read_text()[:420] if (run/'progress.json').exists() else 'No state')
    if stage=='sweep18':
        print('backup',dest.is_dir(),(dest/'config.json').exists(),'files',len(list((run/'cells').glob('*.json'))))
        print((run/'job.log').read_text()[-320:])
        if (run/'report.json').exists():
            r=json.loads((run/'report.json').read_text())
            print('matched',r['count'],[(n,round(x['metrics']['recall8']['mean'],4)) for n,x in sorted(r['arms'].items(),key=lambda a:-a[1]['metrics']['recall8']['mean'])[:5]])

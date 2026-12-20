"""Snapshot both queued stages without altering or interrupting the sampler."""
from pathlib import Path
import tarfile, json
root=Path('/content/pac18')
for n,folder in [('sweep18','llada_methods_20261218'),('round2','llada_round2_20261218')]:
    d=root/n
    if not d.is_dir():continue
    disk=Path('/content/drive/MyDrive/Diffusion_collapse')/folder
    contents=sorted((d/'cells').glob('*.json'))
    print(n,len(contents), 'Drive',disk.is_dir(), 'stage', (d/'progress.json').read_text()[:240] if (d/'progress.json').exists() else '?')
    if (d/'job.log').exists():print((d/'job.log').read_text()[-280:])
    if (d/'resume_error.txt').exists(): print((d/'resume_error.txt').read_text()[-500:])
    tmp=d/'manual_snapshot.tar.gz'
    with tarfile.open(tmp,'w:gz',compresslevel=2) as f:
        for file in [*contents,*d.glob('*.json'),*d.glob('*.md'),*d.glob('*.log')]:
            f.add(file,arcname=file.relative_to(root))

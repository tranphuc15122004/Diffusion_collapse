"""Restore the latest experiment data in a fresh Colab VM, after Drive mount and project setup.
Run only against backup files you created. New files only. Never overwrites existing cells.
"""
from pathlib import Path
import io,json,os,tarfile
root=Path('/content/pac18')
drive=Path('/content/drive/MyDrive/Diffusion_collapse')
sweep=drive/'llada_methods_20261218'
timed=drive/'llada_timed_20261218'

def restore(name,data):
    dst=root/name
    if dst.exists():
        if dst.read_bytes()!=data:
            raise ValueError('Conflicting file '+str(dst))
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix('.restore')
    tmp.write_bytes(data)
    os.replace(tmp,dst)

def restore_cells(src,folder):
    with tarfile.open(src) as package:
        for member in package.getmembers():
            p=Path(member.name)
            if member.isfile() and p.parent==Path(folder) and p.suffix=='.json':
                data=package.extractfile(member).read()
                row=json.loads(data)
                if row['seed'] not in (101,202) or row['nfe']!=32 or len(row['groups'])!=8: raise ValueError(p)
                restore(p,data)

if not drive.is_dir() or not (root/'configs/split_manifest.json').exists():
    raise RuntimeError('Mount Drive and stage the DEV-only package first')
restore_cells(sweep/'matched_references.tar.gz','cells')
for src in sorted((timed/'cells').glob('*.json')):
    restore(Path('timed18/cells')/src.name,src.read_bytes())
if (sweep/'checkpoint.tar.gz').exists():
    restore_cells(sweep/'checkpoint.tar.gz','sweep18/cells')
counts=[len(list((root/folder).glob('*.json'))) for folder in ('cells','timed18/cells','sweep18/cells')]
if counts[0]!=600 or counts[1]>180 or counts[2]>960: raise ValueError(counts)
print('Restored baseline, timing, sweep counts', counts)
print('Run start_timed_colab.py to rebuild the timing report, then start_sweep_colab.py.')

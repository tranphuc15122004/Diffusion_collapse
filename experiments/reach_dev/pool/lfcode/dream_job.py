"""Modal job for run_open_dream.main. Dream's weights are already on this account's volume; nothing is downloaded. Deploy, then spawn: the calls do not need this computer."""
import os, sys
from pathlib import Path
import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from experiments.reach_dev.pool.m3lf.job import CACHE, REMOTE, ROOT, VOLUME, image

app = modal.App('lfopen-dream')
TLC = 'third_party/2-temps-dLLM'  # official TLC code
image = (image.add_local_dir(ROOT / TLC, str(REMOTE / TLC), ignore=lambda p: '.git' in str(p) or str(p).endswith(('.png', '.pdf', '.gif')))
         .add_local_file(ROOT / 'third_party/MANIFEST.json', str(REMOTE / 'third_party/MANIFEST.json')))


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='A100', timeout=2700, retries=0, max_containers=1)
def run(argv: list[str], name: str = 'lfopen_dream'):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    os.environ['HF_HUB_OFFLINE'] = '1'
    from experiments.reach_dev.pool.lfcode.run_open_dream import main
    main([str(CACHE / 'results' / name), *argv], on_item=VOLUME.commit)
    VOLUME.commit()


@app.function(image=image, volumes={str(CACHE): VOLUME}, timeout=300)
def slim(name: str = 'lfopen_dream'):
    """All cells in one small answer (stop positions instead of token ids)."""
    import gzip, json
    rows = [json.loads(p.read_text()) for p in sorted((CACHE / 'results' / name).glob('*.json'))]
    for r in rows:
        ids = r.pop('ids'); r.update(model='dream', head=[x[0] for x in ids], stop=[[p for p, t in enumerate(x) if t in (151643, 151645)] for x in ids])
    return gzip.compress('\n'.join(map(json.dumps, rows)).encode())

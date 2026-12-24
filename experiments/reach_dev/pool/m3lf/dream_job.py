"""Modal job for run_dream.main. Dream's weights are already on this account's volume; nothing is downloaded. Deploy, then spawn."""
import os, sys
from pathlib import Path
import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from experiments.reach_dev.pool.m3lf.job import CACHE, REMOTE, VOLUME, image

app = modal.App('m3lf-dream')


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='A100', timeout=1500, retries=0, max_containers=2)
def run(argv: list[str], name: str = 'm3lf_dream'):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    os.environ['HF_HUB_OFFLINE'] = '1'
    from experiments.reach_dev.pool.m3lf.run_dream import main
    main([str(CACHE / 'results' / name), *argv], on_item=VOLUME.commit)
    VOLUME.commit()


@app.function(image=image, volumes={str(CACHE): VOLUME}, timeout=600)
def slim(name: str = 'm3lf_dream'):
    """All cells as one small file on the volume (stop positions instead of token ids)."""
    import gzip, json
    rows = [json.loads(p.read_text()) for p in sorted((CACHE / 'results' / name).glob('*.json'))]
    for r in rows:
        ids = r.pop('ids'); r.update(model='dream', head=[x[0] for x in ids], stop=[[p for p, t in enumerate(x) if t in (151643, 151645)] for x in ids])
    raw = gzip.compress('\n'.join(map(json.dumps, rows)).encode())
    (CACHE / 'results' / f'{name}_slim.jsonl.gz').write_bytes(raw); VOLUME.commit()
    return len(rows), len(raw)

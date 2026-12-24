"""Modal job for one fifth of the closed questions of the final test (PREREG.md), LLaDA. The weights are already on the account's volume. Deploy, then spawn."""
import os, sys
from pathlib import Path
import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from experiments.reach_dev.pool.m3lf.job import CACHE, REMOTE, ROOT, VOLUME, image

app = modal.App('lfopen')
TLC = 'third_party/2-temps-dLLM'  # official TLC code
image = (image.add_local_dir(ROOT / TLC, str(REMOTE / TLC), ignore=lambda p: '.git' in str(p) or str(p).endswith(('.png', '.pdf', '.gif')))
         .add_local_file(ROOT / 'third_party/MANIFEST.json', str(REMOTE / 'third_party/MANIFEST.json')))


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='A100', timeout=1700, retries=0, max_containers=1)
def run(calls: list[list[str]], name: str = 'lfcode_final'):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    os.environ['HF_HUB_OFFLINE'] = '1'
    from src import model_loader as ml
    from experiments.reach_dev.pool.lfcode import run_open
    from experiments.reach_dev.pool.m3lf import run as base, run_ref
    load, kept = ml.load_model_and_tokenizer, []
    ml.load_model_and_tokenizer = lambda *a, **k: kept[0] if kept else kept.append(load(*a, **k)) or kept[0]
    run_open.setup(); base.generate, base.ARMS = run_open.generate, [*base.ARMS, *run_ref.OFFICIAL]
    for argv in calls:
        base.main([str(CACHE / 'results' / name), *argv], on_item=VOLUME.commit)
    VOLUME.commit()


@app.function(image=image, volumes={str(CACHE): VOLUME}, timeout=300)
def slim(name: str = 'lfcode_final'):
    import gzip, json
    rows = [json.loads(p.read_text()) for p in sorted((CACHE / 'results' / name).glob('*.json'))]
    for r in rows:
        ids = r.pop('ids'); r.update(head=[x[0] for x in ids], stop=[[p for p, t in enumerate(x) if t in (126081, 126348)] for x in ids])
    return gzip.compress('\n'.join(map(json.dumps, rows)).encode())

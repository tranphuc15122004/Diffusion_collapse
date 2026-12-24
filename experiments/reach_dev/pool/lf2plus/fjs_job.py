"""Modal job for run_wide.main (fill, judge, spread). PREREG_FJS.md."""
import os, sys
from pathlib import Path
import modal

REMOTE, CACHE = Path('/workspace/dc'), Path('/mnt/dc-cache')
VOLUME = modal.Volume.from_name('diffusion-collapse-bf16', create_if_missing=True)
SKIP = ('.json', '.csv', '.md', '.log', '.tgz', '.gz', '.npz', '.mjs', '.out', '.sh', '.txt', '.pyc', '.pkl')
app = modal.App('fjs')
ROOT = Path(__file__).resolve().parents[4] if modal.is_local() else Path('/')
image = (modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.6.0', 'transformers==4.57.6', 'accelerate==1.13.0', 'pyyaml==6.0.3', 'scipy==1.16.3',
                 'scikit-learn==1.8.0', 'numpy==2.3.4', 'huggingface_hub==0.36.2', 'einops==0.8.2',
                 'sentencepiece>=0.2.0', 'protobuf>=5.29.0', 'safetensors>=0.4.5')
    .env({'HF_HOME': str(CACHE / 'hf'), 'HF_HUB_CACHE': str(CACHE / 'hf/hub'), 'TOKENIZERS_PARALLELISM': 'false',
          'PYTHONPATH': str(REMOTE), 'OMP_NUM_THREADS': '1'})
    .add_local_dir(ROOT / 'src', str(REMOTE / 'src'), ignore=lambda p: '__pycache__' in str(p))
    .add_local_dir(ROOT / 'experiments/reach_dev', str(REMOTE / 'experiments/reach_dev'),
                   ignore=lambda p: any(k in str(p) for k in ('colab_runs', 'lf_research', 'research_notes', 'cells', 'reports',
                                        'headlog', 'logsmoke', 'new2', '__pycache__')) or str(p).endswith(SKIP)))
for rel in ('configs/r6_protocol.yaml', 'configs/split_manifest.json', 'data/frozen/coverageqa.jsonl',
            'experiments/reach_dev/pool/newq/newq.jsonl', 'third_party/MANIFEST.json', 'third_party/2-temps-dLLM/common/generation/generation.py'):
    image = image.add_local_file(ROOT / rel, str(REMOTE / rel))


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='A100', timeout=2400, retries=0, max_containers=4)
def run(data: str, seed: int, prompt: str = 'chat_template', arms: str = '', limit: int = 0, part: int = 0, parts: int = 1, name: str = 'fjs'):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    os.environ['HF_HUB_OFFLINE'] = '1'  # LLaDA is already on the volume; never download
    from experiments.reach_dev.pool.lf2plus.run_wide import main
    out = CACHE / 'results' / (name + ('_smoke' if limit else '')) / data / prompt
    main([str(out), '--data', data, '--seeds', str(seed), '--limit', str(limit), '--prompt', prompt, '--part', str(part), str(parts), *(['--arms', *arms.split()] if arms else [])],
         on_item=VOLUME.commit)
    VOLUME.commit()


@app.function(image=image, volumes={str(CACHE): VOLUME}, timeout=900)
def slim(name: str = 'fjs'):
    """Keep groups, order, stop positions and texts only, as one small file on the volume."""
    import gzip, json
    keep = ('id', 'seed', 'arm', 'split', 'prompt_mode', 'gold_count', 'groups', 'order', 'texts', 'seconds')
    rows = [json.loads(p.read_text()) for p in sorted((CACHE / 'results' / name).rglob('*.json'))]
    data = '\n'.join(json.dumps({**{k: r[k] for k in keep}, 'head': [x[0] for x in r['ids']],
                                 'verdict_rows': r.get('verdict_rows'), 'verdicts': r.get('verdicts'), 'choice': r.get('choice'), 'stop': [[p for p, t in enumerate(x) if t in (126081, 126348)] for x in r['ids']]}) for r in rows)
    raw = gzip.compress(data.encode())
    (CACHE / 'results' / f'{name}_slim.jsonl.gz').write_bytes(raw)  # the log truncates long lines: fetch with `modal volume get`
    VOLUME.commit()
    print('SLIM', len(rows), 'rows', len(raw), 'bytes')

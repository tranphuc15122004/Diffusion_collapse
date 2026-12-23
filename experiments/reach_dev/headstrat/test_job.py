"""Modal job: the one-time test_unseen run, LLaDA, chat prompt. PREREG_TEST.md. Generation code is run_hnr.main."""
import hashlib, json, os, sys
from pathlib import Path
import modal

REMOTE, CACHE = Path('/workspace/dc'), Path('/mnt/dc-cache')
REV, MODEL = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 'GSAI-ML/LLaDA-8B-Instruct'
VOLUME = modal.Volume.from_name('diffusion-collapse-bf16', create_if_missing=True)
SKIP = ('.json', '.csv', '.md', '.log', '.tgz', '.gz', '.npz', '.mjs', '.out', '.sh', '.txt', '.pyc')
app = modal.App('hnr-test')
ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path('/')
image = (modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.6.0', 'transformers==4.57.6', 'accelerate==1.13.0', 'pyyaml==6.0.3', 'scipy==1.16.3',
                 'scikit-learn==1.8.0', 'numpy==2.3.4', 'huggingface_hub==0.36.2', 'einops==0.8.2',
                 'sentencepiece>=0.2.0', 'protobuf>=5.29.0', 'safetensors>=0.4.5')
    .env({'HF_HOME': str(CACHE / 'hf'), 'HF_HUB_CACHE': str(CACHE / 'hf/hub'), 'TOKENIZERS_PARALLELISM': 'false',
          'PYTHONPATH': str(REMOTE), 'OMP_NUM_THREADS': '1'})
    .add_local_dir(ROOT / 'src', str(REMOTE / 'src'), ignore=lambda p: '__pycache__' in str(p))
    .add_local_dir(ROOT / 'experiments/reach_dev', str(REMOTE / 'experiments/reach_dev'),
                   ignore=lambda p: any(k in str(p) for k in ('colab_runs', 'lf_research', 'research_notes', 'cells',
                                        'headlog', 'logsmoke', 'new2', '__pycache__')) or str(p).endswith(SKIP)))
for rel in ('configs/r6_protocol.yaml', 'configs/split_manifest.json', 'data/frozen/coverageqa.jsonl',
            'third_party/MANIFEST.json', 'third_party/2-temps-dLLM/common/generation/generation.py'):
    image = image.add_local_file(ROOT / rel, str(REMOTE / rel))

ARMS = 'lf_hnr lfstart2 egi_paper tlc_off32 det'


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='L4', timeout=5 * 3600, retries=0, max_containers=4)
def run(seed: int, split: str = 'dev_val', limit: int = 0):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    os.environ['HF_HUB_OFFLINE'] = '1'  # LLaDA is already on the volume; never download
    from experiments.reach_dev.headstrat.run_hnr import main
    out = CACHE / 'results' / ('hnr_test_smoke' if limit else 'hnr_test') / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    main([str(out), '--seeds', str(seed), '--prompt', 'chat_template', '--split', split, '--limit', str(limit),
          '--arms', *ARMS.split()], on_item=VOLUME.commit)
    VOLUME.commit()


@app.function(image=image, volumes={str(CACHE): VOLUME}, timeout=1800)
def slim(seeds: str):
    """Print only the fields analyze.py reads, gzip+base64."""
    import base64, gzip
    sys.path.insert(0, f'{REMOTE}/experiments/reach_dev/headstrat')
    from slim import slim_rows
    data = '\n'.join(slim_rows([CACHE / 'results/hnr_test' / x for x in seeds.split(',')]))
    print('SLIM ' + base64.b64encode(gzip.compress(data.encode())).decode())

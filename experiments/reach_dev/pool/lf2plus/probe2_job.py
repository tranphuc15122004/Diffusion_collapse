"""Modal job for probe2.py (candidate table)."""
import os, sys
from pathlib import Path
import modal

REMOTE, CACHE = Path('/workspace/dc'), Path('/mnt/dc-cache')
VOLUME = modal.Volume.from_name('diffusion-collapse-bf16', create_if_missing=True)
SKIP = ('.json', '.csv', '.md', '.log', '.tgz', '.gz', '.npz', '.mjs', '.out', '.sh', '.txt', '.pyc', '.pkl')
app = modal.App('lf-probe2')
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
            'third_party/MANIFEST.json', 'third_party/2-temps-dLLM/common/generation/generation.py'):
    image = image.add_local_file(ROOT / rel, str(REMOTE / rel))


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='A100', timeout=1800, retries=0, max_containers=2)
def run(part: int = 0, parts: int = 1):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    os.environ['HF_HUB_OFFLINE'] = '1'
    from experiments.reach_dev.pool.lf2plus.probe2 import main
    main(CACHE / 'results/lf_probe.jsonl.gz', CACHE / f'results/lf_probe2_chat_{part}.json', 'chat_template', part, parts)
    VOLUME.commit()

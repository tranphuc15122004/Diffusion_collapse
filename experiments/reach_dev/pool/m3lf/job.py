"""Modal job for run.main and for the BGE-M3 similarities of the open-ended texts (PREREG.md). Deploy, then spawn: the calls do not need this computer."""
import os, sys
from pathlib import Path
import modal

REMOTE, CACHE = Path('/workspace/dc'), Path('/mnt/dc-cache')
VOLUME = modal.Volume.from_name('diffusion-collapse-bf16', create_if_missing=True)
SKIP = ('.json', '.csv', '.md', '.log', '.tgz', '.gz', '.npz', '.mjs', '.out', '.sh', '.txt', '.pyc', '.pkl')
app = modal.App('m3lf')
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
for rel in ('configs/r6_protocol.yaml', 'configs/split_manifest.json', 'data/frozen/coverageqa.jsonl', 'data/frozen/infinity_chat100.jsonl',
            'data/short_answer_suite.jsonl', 'experiments/reach_dev/pool/newq/newq.jsonl'):
    image = image.add_local_file(ROOT / rel, str(REMOTE / rel))


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='A100', timeout=1500, retries=0, max_containers=4)
def run(argv: list[str], name: str = 'm3lf'):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    os.environ['HF_HUB_OFFLINE'] = '1'  # LLaDA is already on the volume
    from experiments.reach_dev.pool.m3lf.run import main
    main([str(CACHE / 'results' / name), *argv], on_item=VOLUME.commit)
    VOLUME.commit()


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='T4', timeout=900, retries=0, max_containers=1)
def similar(groups: dict):
    """{key: [8 texts]} -> {key: 8 x 8 cosine similarities}, BGE-M3, CLS vector, 512 tokens, as in the partner's scoring."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained('BAAI/bge-m3'); model = AutoModel.from_pretrained('BAAI/bge-m3').to('cuda').eval()
    VOLUME.commit()
    texts = sorted({t for v in groups.values() for t in v}, key=len); vec = {}
    with torch.inference_mode():
        for k in range(0, len(texts), 32):
            enc = tok([t or ' ' for t in texts[k:k + 32]], padding=True, truncation=True, max_length=512, return_tensors='pt').to('cuda')
            vec.update(zip(texts[k:k + 32], torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu()))
    out = {}
    for key, v in groups.items():
        x = torch.stack([vec[t] for t in v]); out[key] = [[round(float(z), 5) for z in row] for row in x @ x.T]
    return out


@app.function(image=image, volumes={str(CACHE): VOLUME}, timeout=600)
def slim(name: str = 'm3lf'):
    """All cells as one small file on the volume (stop positions instead of token ids)."""
    import gzip, json
    rows = [json.loads(p.read_text()) for p in sorted((CACHE / 'results' / name).glob('*.json'))]
    for r in rows:
        ids = r.pop('ids'); r.update(head=[x[0] for x in ids], stop=[[p for p, t in enumerate(x) if t in (126081, 126348)] for x in ids])
    raw = gzip.compress('\n'.join(map(json.dumps, rows)).encode())
    (CACHE / 'results' / f'{name}_slim.jsonl.gz').write_bytes(raw); VOLUME.commit()
    return len(rows), len(raw)

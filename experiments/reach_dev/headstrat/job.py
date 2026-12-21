"""Modal job: LFstart2 with and without a stratified head token, plus Det/TLC10/EGI, on one seed and split."""
import hashlib, json, os, sys, time
from pathlib import Path
import modal

REMOTE, CACHE = Path('/workspace/dc'), Path('/mnt/dc-cache')
REV, MODEL = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 'GSAI-ML/LLaDA-8B-Instruct'
VOLUME = modal.Volume.from_name('diffusion-collapse-bf16', create_if_missing=True)
SKIP = ('.json', '.csv', '.md', '.log', '.tgz', '.gz', '.npz', '.mjs', '.out', '.sh', '.txt', '.pyc')
app = modal.App('headstrat')
ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path('/')
image = (modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.6.0', 'transformers==4.57.6', 'accelerate==1.13.0', 'pyyaml==6.0.3', 'scipy==1.16.3',
                 'scikit-learn==1.8.0', 'numpy==2.3.4', 'huggingface_hub==0.36.2', 'einops==0.8.2',
                 'sentencepiece>=0.2.0', 'protobuf>=5.29.0', 'safetensors>=0.4.5')
    .env({'HF_HOME': str(CACHE / 'hf'), 'HF_HUB_CACHE': str(CACHE / 'hf/hub'), 'TOKENIZERS_PARALLELISM': 'false',
          'PYTHONPATH': str(REMOTE), 'OMP_NUM_THREADS': '1'})
    .add_local_dir(ROOT / 'src', str(REMOTE / 'src'), ignore=lambda p: '__pycache__' in str(p))
    .add_local_dir(ROOT / 'experiments/reach_dev', str(REMOTE / 'experiments/reach_dev'),
                   ignore=lambda p: any(k in str(p) for k in ('colab_runs', 'lf_research', 'research_notes',
                                        'strat_cells', '__pycache__')) or str(p).endswith(SKIP)))
for rel in ('configs/r6_protocol.yaml', 'configs/split_manifest.json', 'data/frozen/coverageqa.jsonl'):
    image = image.add_local_file(ROOT / rel, str(REMOTE / rel))

ARMS = ['lf_strat', 'lf_iid', 'det', 'tlc10', 'egi']


def items(split):
    from src.data_utils import load_frozen_dataset
    ids = set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa'][split])
    rows = sorted(load_frozen_dataset('coverageqa', allowed_ids=ids), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
    assert len(rows) == {'dev_touched': 30, 'val_unseen': 20}[split]
    return rows


def cell(model, tok, proto, table, item, seed, arm):
    from unittest.mock import patch
    from src import llada_sampler as llada
    from experiments.reach_dev.rollout import rollout
    from experiments.reach_dev.leftloop.policy import sample
    from experiments.reach_dev.strat.run import patched
    if not arm.startswith('lf_'):
        return rollout(model, tok, proto, table, item, seed, arm)
    calls, offset = [], int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
    with patch.object(llada, 'sample_candidates_and_rank_stats',
                      patched(llada.sample_candidates_and_rank_stats, seed * 1000003 + offset,
                              arm == 'lf_strat', False, calls, {})):
        row = sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
    assert len(calls) == 32, len(calls)
    row.pop('lf_trace', None)
    return row


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='L4', timeout=7200, retries=0, max_containers=1)
def run(seed: int, split: str, limit: int = 0):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    import torch
    from huggingface_hub import snapshot_download
    from src.data_utils import load_protocol
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    snapshot_download(MODEL, revision=REV, allow_patterns=['*.py', '*.json', '*.safetensors', '*.model', '*.txt'])
    VOLUME.commit()
    os.environ['HF_HUB_OFFLINE'] = '1'
    assert torch.cuda.is_bf16_supported()
    proto = load_protocol('configs/r6_protocol.yaml')
    model, tok = load_model_and_tokenizer(MODEL, proto, True, precision='bf16', revision=REV)
    table = build_role_lookup_table(tok, model.config.vocab_size, [126081, 126348], mask_token_id=126336, device=model.device)
    out = CACHE / 'results/headstrat' / f'{seed}_{split}'
    out.mkdir(parents=True, exist_ok=True)
    rows = items(split)[:limit or None]
    for n, item in enumerate(rows):
        for arm in ARMS:
            dest = out / f"{seed}_{item['id']}_{arm}.json"
            if dest.exists():
                continue
            row = cell(model, tok, proto, table, item, seed, arm)
            row.update(arm=arm, split=split, backend=f'modal_{torch.cuda.get_device_name()}_{torch.__version__}')
            dest.with_suffix('.tmp').write_text(json.dumps(row)); dest.with_suffix('.tmp').replace(dest)
            print(seed, split, n, arm, round(row['seconds'], 1), sum(g is not None for g in row['groups']),
                  [o[0] for o in row['order']], flush=True)
        VOLUME.commit()
    (out / ('smoke' if limit else 'complete')).write_text('ok'); VOLUME.commit()
    return f'{seed} {split} {len(rows)} done'

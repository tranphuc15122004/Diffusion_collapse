"""Modal job: HNR on a second model, Dream-v0-Instruct-7B. PREREG_DREAM.md. Same questions, prompt, grader and arms."""
import hashlib, json, os, sys
from pathlib import Path
import modal

REMOTE, CACHE = Path('/workspace/dc'), Path('/mnt/dc-cache')
REV, MODEL = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 'GSAI-ML/LLaDA-8B-Instruct'
VOLUME = modal.Volume.from_name('diffusion-collapse-bf16', create_if_missing=True)
SKIP = ('.json', '.csv', '.md', '.log', '.tgz', '.gz', '.npz', '.mjs', '.out', '.sh', '.txt', '.pyc')
app = modal.App('hnr-dream')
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

ARMS = ['lf_hnr', 'lfstart2', 'det', 'tlc10', 'egi', 'sr_det']
DREAM, DREAM_REV = 'Dream-org/Dream-v0-Instruct-7B', '05334cb9faaf763692dcf9d8737c642be2b2a6ae'
DREAM_MASK, DREAM_STOP = 151666, [151643, 151645]


def items():
    from src.data_utils import load_frozen_dataset
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    which = {i: s for s in ('dev_touched', 'val_unseen') for i in split[s]}
    rows = sorted(load_frozen_dataset('coverageqa', allowed_ids=set(which)),
                  key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
    assert len(rows) == 50
    return rows, which


def pred_match(pred, order):
    """Share of predicted commits (per path, per step) that were realised at that step."""
    hit = tot = 0
    for s, picks in enumerate(pred):
        for k, row in enumerate(picks.tolist()):
            for j in row:
                if order[k][j] >= s + 1:  # position still masked at step s
                    tot += 1
                    hit += order[k][j] == s + 1
    return hit / max(tot, 1)


def cell(model, tok, proto, table, item, seed, arm, seen, mode='unified_fewshot'):
    from unittest.mock import patch
    import torch
    from src import llada_sampler as llada, model_loader as ml
    from experiments.reach_dev.rollout import rollout
    from experiments.reach_dev.leftloop.policy import sample
    from experiments.reach_dev.headstrat.hnr import make_hnr
    from experiments.reach_dev.headstrat.srep import make_sr
    original = ml.sample_candidates_and_rank_stats
    offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
    g = torch.Generator(device=model.device).manual_seed(seed * 1000003 + offset)
    from experiments.reach_dev.headstrat.run_hnr import OFFICIAL, official
    if arm in OFFICIAL:
        return official(model, tok, proto, item, seed, arm, mode=mode, arch='dream', mask=DREAM_MASK, stops=tuple(DREAM_STOP), rev=DREAM_REV)
    if arm in ('det', 'tlc10', 'egi'):
        return rollout(model, tok, proto, table, item, seed, arm)
    if arm == 'lfstart2':
        return sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
    wrap = {'det_hnr': lambda: make_hnr(original, seen, g), 'lf_hnr': lambda: make_hnr(original, seen, g, predict=False),
            'sr_det': lambda: make_sr(original, seen, {}, llada.compute_rank_distribution_probs, generator=g)}[arm]()
    with patch.object(ml, 'sample_candidates_and_rank_stats', wrap):
        if arm == 'lf_hnr':
            return sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
        return rollout(model, tok, proto, table, item, seed, 'det')


@app.function(image=image, volumes={str(CACHE): VOLUME}, gpu='L4', timeout=4 * 3600, retries=0, max_containers=4)
def run(seed: int, limit: int = 0, arms: str = ' '.join(ARMS), folder: str = 'hnr_dream', prompt: str = 'unified_fewshot'):
    os.chdir(REMOTE); sys.path.insert(0, str(REMOTE))
    import torch
    os.environ['HF_HUB_OFFLINE'] = '1'  # Dream is already on the volume; never download
    from src import llada_sampler as llada, model_loader as ml
    from src.data_utils import load_protocol
    from src.rcd_sampler import build_role_lookup_table
    from experiments.reach_dev.headstrat import hnr, srep
    from experiments.reach_dev.headstrat.run_hnr import check_prompt, use_prompt
    use_prompt(prompt)
    hnr.MASK = srep.MASK = DREAM_MASK
    proto = load_protocol('configs/r6_protocol.yaml')
    model, tok = ml.load_model_and_tokenizer(DREAM, proto, True, precision='bf16', revision=DREAM_REV)
    assert next(model.parameters()).dtype == torch.bfloat16
    table = build_role_lookup_table(tok, model.config.vocab_size, DREAM_STOP, mask_token_id=DREAM_MASK, device=model.device)
    ml.get_ass_transfer_counts = lambda n: [2] * 32  # exactly 2 commits per step, as in the LLaDA runs

    def generate(model, tok, prompts, **kw):
        out = ml.generate_dream_batch(model, tok, prompts, use_ass_schedule=True, stop_token_ids=tuple(DREAM_STOP), **kw)
        assert not (out['gen_ids'] == DREAM_MASK).any()
        for row in out['unmask_steps'].tolist():
            first = min(row)
            assert sorted(row) == sorted(list(range(first, first + 32)) * 2), row
        out['nfe'] = 32
        return out
    llada.generate_llada_batch = generate
    seen = {}
    model.register_forward_pre_hook(lambda m, args, kwargs: seen.__setitem__(
        'x', args[0] if args else kwargs['input_ids']), with_kwargs=True)
    out = CACHE / 'results' / folder / (f'smoke{seed}' if limit else str(seed))
    out.mkdir(parents=True, exist_ok=True)
    rows, which = items()
    for n, item in enumerate(rows[:limit or None]):
        for arm in arms.split():
            dest = out / f"{seed}_{item['id']}_{arm}.json"
            if dest.exists():
                continue
            row = cell(model, tok, proto, table, item, seed, arm, seen, prompt)
            check_prompt(seen, tok, proto, item, prompt)
            row.pop('lf_trace', None)
            row.update(arm=arm, prompt_mode=prompt, revision=DREAM_REV, model=DREAM, split=which[item['id']], backend=f'modal_{torch.cuda.get_device_name()}_{torch.__version__}')
            dest.with_suffix('.tmp').write_text(json.dumps(row)); dest.with_suffix('.tmp').replace(dest)
            print(seed, n, arm, round(row['seconds'], 1), sum(g is not None for g in row['groups']),
                  len({x for x in row['groups'] if x is not None}), *([row['texts'][:3], row['order'][0][:6]] if limit else []), flush=True)
        VOLUME.commit()
    (out / 'complete').write_text('ok'); VOLUME.commit()
    return f'{seed} {len(rows[:limit or None])} done'


@app.function(image=image, volumes={str(CACHE): VOLUME}, timeout=1800)
def analyze(pairs: str):
    """Run analyze.py on the volume and return only the text table (saves network)."""
    import subprocess
    os.chdir(REMOTE)
    env = dict(os.environ, ARMS=' '.join(ARMS), PAIRS=pairs)
    return subprocess.run([sys.executable, 'experiments/reach_dev/headstrat/analyze.py', str(CACHE / 'results/hnr_dream')],
                          env=env, capture_output=True, text=True).stdout


@app.function(image=image, volumes={str(CACHE): VOLUME}, timeout=1800)
def slim(seeds: str = '3131,3232', folder: str = 'hnr_dream'):
    """Print only the fields analyze.py reads, gzip+base64 (smoke dir excluded)."""
    import base64, gzip
    sys.path.insert(0, f'{REMOTE}/experiments/reach_dev/headstrat')
    from slim import slim_rows
    data = '\n'.join(slim_rows([CACHE / 'results' / folder / x for x in seeds.split(',')]))
    print('SLIM ' + base64.b64encode(gzip.compress(data.encode())).decode())

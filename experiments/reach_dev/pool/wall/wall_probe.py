"""One forward pass per canvas: head law of position 0 when stop tokens are placed by hand (PREREG_WALL.md)."""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
REV, MASK, EOS, L = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 126336, 126081, 64
STOPS = [126081, 126348]
WALL, SINGLE, CTRL = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48], [1, 2, 3, 4, 5, 6, 8, 16], [2, 3, 6]


@torch.inference_mode()
def main(out, limit):
    from src.data_utils import load_protocol, load_frozen_dataset, format_prompt
    from src.model_loader import load_model_and_tokenizer
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    ids = set(split['dev_touched']) | set(split['val_unseen'])
    assert not ids & set(split['test_unseen'])
    items = sorted(load_frozen_dataset('coverageqa', allowed_ids=ids), key=lambda r: r['id'])[:limit or None]
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    nl = tok('\n', add_special_tokens=False)['input_ids'][-1]
    names = ['none'] + [f'wall{d}' for d in WALL] + [f'one{d}' for d in SINGLE] + [f'nl{d}' for d in CTRL]
    res = {}
    t0 = time.time()
    for mode in ('unified_fewshot', 'chat_template'):
        for n, item in enumerate(items):
            p = torch.tensor(tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids'])
            def law(canvas):
                x = torch.cat([p.expand(len(canvas), -1), canvas], 1).to(model.device)
                return torch.cat([model(b).logits[:, len(p):].float().softmax(-1).cpu() for b in x.split(8)])
            C = torch.full((len(names), L), MASK)
            for i, name in enumerate(names):
                kind, d = name.rstrip('0123456789'), int(name.lstrip('nonewal') or 0) if name != 'none' else 0
                if kind == 'wall': C[i, d:] = EOS
                elif kind == 'one': C[i, d] = EOS
                elif kind == 'nl': C[i, d:] = nl
            q = law(C)
            top = q[:, 0].topk(64, -1)
            v = q[0, 2].topk(16)
            T = torch.full((16, L), MASK); T[:, 2] = v.indices
            tq = law(T)[:, 0].topk(64, -1)
            k = f'{mode}|{item["id"]}|'
            res[k + 'ids'], res[k + 'p'] = top.indices.int().numpy(), top.values.half().numpy()
            res[k + 'stop'] = q[0, :16][:, STOPS].sum(-1).half().numpy()
            res[k + 'tower_v'], res[k + 'tower_pv'] = v.indices.int().numpy(), v.values.half().numpy()
            res[k + 'tower_ids'], res[k + 'tower_p'] = tq.indices.int().numpy(), tq.values.half().numpy()
            if n % 10 == 0: print(mode, n, round(time.time() - t0, 1), flush=True)
    res['names'] = np.array(names)
    np.savez_compressed(out, **res)
    print('DONE', len(items), round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))

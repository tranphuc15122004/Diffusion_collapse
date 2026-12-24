"""One forward pass per prompt: the token law of the first positions on the empty canvas (step 0 of the sampler, same prompt, nucleus and temperature). No generation, no scoring.
usage: python -u -m experiments.reach_dev.pool.lfcode.probe0 out.npz"""
import os, sys
from pathlib import Path
import numpy as np, torch
from experiments.reach_dev.pool.m3lf import run

KEEP = {'newq': 1, 'infchat': 24}  # how many leading positions to store


@torch.inference_mode()
def main(out):
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, format_prompt
    from src.model_loader import load_model_and_tokenizer
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / run.REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=run.REV)
    keep = {}
    for data, modes in (('newq', ('unified_fewshot', 'chat_template')), ('infchat', ('chat_template',))):
        n = run.SIZE[data][0]
        for mode in modes:
            for item in run.load(data):
                x = torch.tensor(tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids'], device=model.device)
                x = torch.cat((x, torch.full((n,), run.MASK, device=x.device)))[None].expand(8, -1)  # eight rows, as in the sampler
                z = model(x).logits[:1, -n:][:, :KEEP[data]].float()
                z[..., run.MASK] = -torch.inf
                s = llada.sample_candidates_and_rank_stats(z, temperature=.6, top_p=.95, rank_temperature=.6, rank_apply_top_p=False)
                key = f"{data}|{mode}|{item['id']}"
                p, i = s['sample_probs'][0].topk(400, -1)  # nucleus law; zero outside it
                r, j = s['raw_probs'][0].topk(400, -1)
                m = int((p > 0).sum(-1).max())
                keep.update({key + '|p': p[:, :m].cpu().numpy(), key + '|i': i[:, :m].cpu().numpy(), key + '|raw': r[:, :200].half().cpu().numpy(), key + '|j': j[:, :200].cpu().numpy()})
            print(data, mode, len(keep), flush=True)
    np.savez_compressed(out, **keep)


if __name__ == '__main__':
    main(sys.argv[1])

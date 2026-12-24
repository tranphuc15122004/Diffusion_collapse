"""Second probe, still no generation. usage: python -u -m experiments.reach_dev.pool.lfcode.probe1 out.npz
new questions, both prompts: (a) law of position 0 with the stop wall at distance d, (b) stop mass of every position on the empty canvas, (c) the model's yes-probability of the likely first tokens.
open-ended prompts and new questions: (d) walk along the forced tokens (nucleus of one token) to the first fork; law and yes-probabilities there."""
import os, sys, time
from pathlib import Path
import numpy as np, torch
from experiments.reach_dev.pool.m3lf import run

WALLS, EOS = (2, 3, 4, 5, 6, 8, 12, 16), 126081


@torch.inference_mode()
def main(out):
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, format_prompt
    from src.model_loader import load_model_and_tokenizer
    from experiments.reach_dev.pool.m3plus.verdict import Verdict
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / run.REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=run.REV)

    def law(z):
        z = z.float().clone(); z[..., run.MASK] = -torch.inf
        s = llada.sample_candidates_and_rank_stats(z, temperature=.6, top_p=.95, rank_temperature=.6, rank_apply_top_p=False)
        return s['sample_probs'], s['raw_probs']

    def top(p, k):
        v, i = p.topk(k, -1); return v.float().cpu().numpy(), i.cpu().numpy()
    keep, t0 = {}, time.monotonic()
    for data, modes in (('newq', ('unified_fewshot', 'chat_template')), ('infchat', ('chat_template',))):
        n = run.SIZE[data][0]
        for mode in modes:
            for item in run.load(data):
                key = f"{data}|{mode}|{item['id']}|"
                p = torch.tensor(tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids'], device=model.device)
                x = torch.cat((p, torch.full((n,), run.MASK, device=p.device)))[None]
                ver = Verdict(model, tok, item.get('question') or item['query'], {})
                q, raw = law(model(x).logits[:, -n:])
                keep[key + 'stop'] = q[0][:, list(run.STOPS)].sum(-1).cpu().numpy(); keep[key + 'rawstop'] = raw[0][:, list(run.STOPS)].sum(-1).cpu().numpy()
                if data == 'newq':
                    w = x.repeat(len(WALLS), 1)
                    for r, d in enumerate(WALLS):
                        w[r, len(p) + d:] = EOS
                    qw, _ = law(model(w).logits[:, -n:][:, :1]); keep[key + 'wp'], keep[key + 'wi'] = top(qw[:, 0], 40)
                    cand = sorted({*raw[0, 0].topk(24).indices.tolist(), *torch.where(qw[:, 0].amax(0) > 0)[0].tolist(), *torch.where(q[0, 0] > 0)[0].tolist()})
                    keep[key + 'ci'], keep[key + 'cy'] = np.array(cand), np.array(ver(cand), dtype=np.float32)
                # walk to the first fork
                j, y, forced = 0, x.clone(), []
                while j < 24:
                    qj = q[0, j]
                    if int((qj > 0).sum()) > 1:
                        break
                    forced.append(int(qj.argmax())); y[0, len(p) + j] = forced[-1]; j += 1
                    q, raw = law(model(y).logits[:, -n:])
                j = min(j, 23); keep[key + 'forced'] = np.array(forced); keep[key + 'fp'], keep[key + 'fi'] = top(q[0, j], 60); keep[key + 'fr'], keep[key + 'fj'] = top(raw[0, j], 60)
            print(data, mode, len(keep), round(time.monotonic() - t0), flush=True)
    np.savez_compressed(out, **keep)


if __name__ == '__main__':
    main(sys.argv[1])

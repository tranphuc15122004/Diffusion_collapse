"""Third check of PREREG_VERIFY.md: verdict on the first token with and without masks after it."""
import json, os, sys
from pathlib import Path
import torch
REV, MASK, EOS = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 126336, 126081
TAIL = ' Only provide the answer without explanation or punctuation.'


@torch.inference_mode()
def main(cands, out):
    from src.data_utils import load_protocol, load_frozen_dataset
    from src.model_loader import load_model_and_tokenizer
    from verdict import Verdict, YES, NO, ASK
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    ids = set(split['dev_touched']) | set(split['val_unseen']); assert not ids & set(split['test_unseen'])
    items = {r['id']: r for r in load_frozen_dataset('coverageqa', allowed_ids=ids)}
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), load_protocol('configs/r6_protocol.yaml'), True, precision='bf16', revision=REV)
    rows = json.loads(Path(cands).read_text())
    for q in sorted({r['q'] for r in rows}):
        R = [r for r in rows if r['q'] == q]; text = items[q]['question']; v = Verdict(model, tok, text, {})
        core = text.replace(TAIL, '').strip().rstrip('.')
        enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
        ask = ASK.replace('Proposed answer: %s', 'The proposed answer starts with: %s')
        a, b = (enc(tok.apply_chat_template([{'role': 'user', 'content': ask % (core + '.', c)}], tokenize=False, add_generation_prompt=True)) for c in ('\u241f', '\u2603'))
        i = next(k for k in range(len(a)) if a[k] != b[k]); j = next(k for k in range(1, len(a)) if a[-k] != b[-k])
        while i and tok.decode(a[:i]).endswith((' ', '\ufffd')): i -= 1
        pre2, post2 = a[:i], a[len(a) - j + 1:]
        forms = dict(open=lambda h: v.pre + [h] + [MASK] * 3 + v.post, bare=lambda h: v.pre + [h] + v.post, starts=lambda h: pre2 + [h] + post2)
        for name, f in forms.items():
            x = torch.tensor([f(r['h']) + [MASK, EOS] for r in R], device=model.device)
            z = torch.cat([model(p).logits[:, -2].float() for p in x.split(4)])
            for r, s in zip(R, (z[:, YES].logsumexp(-1) - z[:, NO].logsumexp(-1)).tolist()): r[name] = s
        if q == rows[0]['q']: print({n: tok.decode(f(R[0]['h']))[-150:] for n, f in forms.items()}, flush=True)
        for r in R: r['len'] = len(enc(' ' + r['text']))
    Path(out).write_text(json.dumps([{k: r[k] for k in ('q', 'h', 'y', 'n', 'len', 'open', 'bare', 'starts')} for r in rows])); print('DONE', len(rows), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

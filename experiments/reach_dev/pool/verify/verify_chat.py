"""Same first-token verdict, on the first tokens the chat prompt produces (labels: stored chat run, dev/val). Uses the live Verdict class."""
import gzip, json, os, sys, collections
from pathlib import Path
import torch
REV = '08b83a6feb34df1a6011b80c3c00c7563e963b07'


@torch.inference_mode()
def main(heads, out):
    from src.data_utils import load_protocol, load_frozen_dataset, format_prompt
    from src.model_loader import load_model_and_tokenizer
    from verdict import Verdict
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    ids = set(split['dev_touched']) | set(split['val_unseen']); assert not ids & set(split['test_unseen'])
    items = {r['id']: r for r in load_frozen_dataset('coverageqa', allowed_ids=ids)}
    T = collections.defaultdict(lambda: [0, 0])
    for k, (c, n) in json.load(gzip.open(heads, 'rt')).items():
        arm, q, t = k.split('|'); T[q, int(t)][0] += c; T[q, int(t)][1] += n
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    rows = []
    for q in sorted({q for q, _ in T}):
        toks = [t for (a, t), v in T.items() if a == q and v[1] >= 2]
        if not toks: continue
        p = torch.tensor([tok(format_prompt(items[q], proto, mode='chat_template', tokenizer=tok), add_special_tokens=False)['input_ids'] + [126336] * 64], device=model.device)
        lp = model(p).logits[0, -64].float().log_softmax(-1)
        for t, y in zip(toks, Verdict(model, tok, items[q]['question'], {})(toks)):
            c, n = T[q, t]; rows.append(dict(q=q, h=t, y=c / n >= .5, n=n, rate=c / n, base=float(lp[t]), yesno_open=y))
    Path(out).write_text(json.dumps(rows)); print('DONE', len(rows), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

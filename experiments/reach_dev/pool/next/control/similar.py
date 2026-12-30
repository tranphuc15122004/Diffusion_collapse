"""Cosine similarities of the eight drafts of every long answer of this run, with BGE-M3 (CLS vector, 512 tokens), as for the other methods. usage: python -m experiments.reach_dev.pool.next.control.similar ket_qua_doi_chung path_of_the_model"""
import json, sys
from pathlib import Path
import torch
from . import pack


@torch.inference_mode()
def main(out, path):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; model = AutoModel.from_pretrained(path, torch_dtype=torch.float32).to(dev).eval(); target = Path(out) / 'long_sims.jsonl'; done = {r['key'] for r in pack.rows(target)}
    if target.exists():  # a line that was cut when the run was stopped
        b = target.read_bytes(); target.write_bytes(b[:b.rfind(b'\n') + 1])
    with target.open('a') as f:
        for r in pack.rows(Path(out) / 'cells.jsonl'):
            k = '|'.join((r['model'], r['arm'], str(r['seed']), r['id']))
            if r['data'] != 'inftest' or k in done: continue
            enc = tok([(t or '').strip() or ' ' for t in r['texts']], padding=True, truncation=True, max_length=512, return_tensors='pt').to(dev); x = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1)
            f.write(json.dumps(dict(key=k, sim=[[round(v, 4) for v in w] for w in (x @ x.T).tolist()])) + '\n'); done.add(k)
    print(len(done), 'cells embedded')


if __name__ == '__main__': main(*sys.argv[1:3])

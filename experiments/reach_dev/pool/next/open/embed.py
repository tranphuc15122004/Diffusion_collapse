"""python embed.py cells.jsonl sims.jsonl: cosine similarities of the eight drafts of every cell with BGE-M3 (CLS vector, 512 tokens), as in m3lf/job.py. Runs beside the model on the GPU machine."""
import json, sys
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer
tok = AutoTokenizer.from_pretrained('BAAI/bge-m3'); model = AutoModel.from_pretrained('BAAI/bge-m3', torch_dtype=torch.float16).to('cuda').eval()
key, out = lambda r: f"{r['id']}|{r['seed']}|{r['arm']}", Path(sys.argv[2]); done = {json.loads(l)['key'] for l in open(out)} if out.exists() else set()
rows = [r for r in map(json.loads, open(sys.argv[1])) if key(r) not in done]
with open(out, 'a') as f, torch.inference_mode():
    for r in rows:
        enc = tok([t.strip() or ' ' for t in r['texts']], padding=True, truncation=True, max_length=512, return_tensors='pt').to('cuda'); x = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1)
        f.write(json.dumps(dict(key=key(r), sim=[[round(v, 5) for v in w] for w in (x @ x.T).tolist()])) + '\n')
print(len(rows), 'cells embedded')

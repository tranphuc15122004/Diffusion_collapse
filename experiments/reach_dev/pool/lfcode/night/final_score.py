"""on the server, no GPU needed: gathers the cells of the given folders into one small file and computes the text similarities of the open-ended ones (BGE-M3, CLS vector, 512 tokens, as in the partner's scoring and night_score.py).
usage: OMP_NUM_THREADS=16 python final_score.py name folder [folder ...]     writes name_cells.jsonl.gz and name_sims.json; prints counts only, no scores"""
import gzip, json, sys, time
from pathlib import Path
name, folders = sys.argv[1], sys.argv[2:]
rows = [(f, json.loads(p.read_text())) for f in folders if Path(f).is_dir() for p in sorted(Path(f).glob('*.json'))]
key = lambda f, r: f"{f}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}"; clean = lambda t: (t or '').strip()
out = Path(f'{name}_sims.json'); S = json.loads(out.read_text()) if out.exists() else {}
G = {key(f, r): [clean(t) for t in r['texts']] for f, r in rows if r['data'] in ('infchat', 'inftest', 'newopen')}; G = {k: v for k, v in G.items() if k not in S}
if G:
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(16); snap = str(next(Path('/dev/shm/dc_night_hf/models--BAAI--bge-m3/snapshots').iterdir()))
    tok = AutoTokenizer.from_pretrained(snap); model = AutoModel.from_pretrained(snap, dtype=torch.float32).eval(); texts = sorted({t for v in G.values() for t in v}, key=len); vec = {}
    with torch.inference_mode():
        for k in range(0, len(texts), 32):
            enc = tok([t or ' ' for t in texts[k:k + 32]], padding=True, truncation=True, max_length=512, return_tensors='pt')
            vec.update(zip(texts[k:k + 32], torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1)))
    for k, v in G.items():
        x = torch.stack([vec[t] for t in v]); S[k] = [[round(float(z), 5) for z in row] for row in x @ x.T]
    out.write_text(json.dumps(S))
stops = (126081, 126348, 151643, 151645)
for f, r in rows:
    ids, order = r.pop('ids'), r.pop('order', None); r.pop('floor', None); r.pop('yes', None); r.pop('options', None)
    if r['arm'].startswith('log_'): r.pop('first', None)  # read on the server by stop_kind.py
    r.update(folder=f, head=[x[0] for x in ids], stop=[next((p for p, t in enumerate(x) if t in stops), len(x)) for x in ids])
    if order: r['order'] = [[o[0]] for o in order]  # step at which the first token was written
Path(f'{name}_cells.jsonl.gz').write_bytes(gzip.compress('\n'.join(json.dumps(r) for _, r in rows).encode()))
print(time.strftime('%T'), len(rows), 'cells,', len(G), 'new text groups,', len(S), 'in all;', round(Path(f'{name}_cells.jsonl.gz').stat().st_size / 1e6, 2), 'MB', flush=True)

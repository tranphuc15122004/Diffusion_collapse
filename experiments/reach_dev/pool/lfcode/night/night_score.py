"""runs on the server between two plans: text similarities of every open-ended cell (BGE-M3, CLS vector, 512 tokens, as in the partner's scoring) and one small file with all cells.
usage: python night_score.py [cpu]     prints counts only, no scores"""
import gzip, json, sys, time
from pathlib import Path
import torch
FOLDERS = ['night_smoke', 'night_dev', 'night_test', 'night_fresh', 'night_smoke_dream', 'night_dev_dream', 'night_test_dream', 'night_log', 'night_log_dream', 'lfcode_final', 'lfcode_dev', 'm3lf_covdev']
key = lambda f, r: f"{f}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}"
clean = lambda t: (t or '').strip()
rows = [(f, json.loads(p.read_text())) for f in FOLDERS if Path(f).is_dir() for p in sorted(Path(f).glob('*.json'))]
out = Path('night_sims.json'); S = json.loads(out.read_text()) if out.exists() else {}
G = {key(f, r): [clean(t) for t in r['texts']] for f, r in rows if r['data'] in ('infchat', 'inftest', 'newopen')}; G = {k: v for k, v in G.items() if k not in S}
if sys.argv[2:]: G = dict(list(G.items())[:int(sys.argv[2])])
if G:
    from transformers import AutoModel, AutoTokenizer
    dev = 'cpu' if sys.argv[1:2] == ['cpu'] else 'cuda'; snap = str(next(Path('/dev/shm/dc_night_hf/models--BAAI--bge-m3/snapshots').iterdir()))
    tok = AutoTokenizer.from_pretrained(snap); model = AutoModel.from_pretrained(snap, dtype=torch.float32).to(dev).eval(); texts = sorted({t for v in G.values() for t in v}, key=len); vec = {}
    with torch.inference_mode():
        for k in range(0, len(texts), 32):
            enc = tok([t or ' ' for t in texts[k:k + 32]], padding=True, truncation=True, max_length=512, return_tensors='pt').to(dev)
            vec.update(zip(texts[k:k + 32], torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu()))
    for k, v in G.items():
        x = torch.stack([vec[t] for t in v]); S[k] = [[round(float(z), 5) for z in row] for row in x @ x.T]
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(S)); tmp.replace(out)
stops = (126081, 126348, 151643, 151645)
for f, r in rows:
    ids = r.pop('ids'); r.pop('order', None); r.pop('floor', None); r.pop('yes', None); r.update(folder=f, head=[x[0] for x in ids], stop=[next((p for p, t in enumerate(x) if t in stops), len(x)) for x in ids])
Path('night_cells.jsonl.gz').write_bytes(gzip.compress('\n'.join(json.dumps(r) for _, r in rows).encode()))
print(time.strftime('%T'), len(rows), 'cells,', len(G), 'new text groups,', len(S), 'in all;', round(Path('night_cells.jsonl.gz').stat().st_size / 1e6, 2), 'MB', flush=True)

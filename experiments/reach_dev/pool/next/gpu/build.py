"""Packs the code for the GPU machine. No reference answers: every data file of the old package is left out, only prompts are added. Run at the project root."""
import gzip, hashlib, io, json, tarfile
from pathlib import Path
N = Path('experiments/reach_dev/pool/next'); files = {}
with tarfile.open('experiments/reach_dev/pool/scout_run/b200_1card.tar.gz') as t:
    for m in t.getmembers():
        n = m.name.split('/', 1)[1]
        if m.isfile() and Path(n).suffix in ('.py', '.yaml') or n.startswith('third_party/') and m.isfile() and not n.endswith(('.jsonl', '.csv')): files[n] = t.extractfile(m).read()
for f in ('branch.py', 'write.py', 'method.py'): files[f'experiments/reach_dev/pool/next/{f}'] = (N / f).read_bytes()
files['serve.py'], files['seq.sh'] = (N / 'gpu/serve.py').read_bytes(), (N / 'gpu/seq.sh').read_bytes()
files['jobs/b0.py'], files['later/c1.py'], files['later/c2.py'] = (N / 'gpu/jobs/b0.py').read_bytes(), (N / 'gpu/jobs/c1.py').read_bytes(), (N / 'gpu/jobs/later/c2.py').read_bytes()
files['questions_dev.jsonl'] = b''.join(l for l in (N / 'questions_dev.jsonl').read_bytes().splitlines(True) if json.loads(l)['half'] == 'A')  # half B stays here
which = set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['infinity_chat100']['dev_touched'])
rows = [json.loads(l) for l in open('data/frozen/infinity_chat100.jsonl')]; rows = [dict(id=r['id'], query=r['query']) for r in rows if r['id'] in which]; assert len(rows) == 30, len(rows)
files['open_dev.jsonl'] = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()
bad = [n for n, b in files.items() if n.endswith('.jsonl') and any(set(json.loads(l)) - {'id', 'half', 'question', 'query'} for l in b.decode().splitlines())]; assert not bad, bad  # the prompt and nothing else
files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in sorted(files.items())).encode()
with open(N / 'gpu/next.tmp', 'wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
    for n, b in sorted(files.items()):
        i = tarfile.TarInfo(n); i.size, i.mode = len(b), 0o644; t.addfile(i, io.BytesIO(b))
(N / 'gpu/next.tmp').replace(N / 'gpu/next.tar.gz')  # in one step: the request for a machine may be reading it
print(len(files), 'files', (N / 'gpu/next.tar.gz').stat().st_size, 'bytes | data files:', [n for n in files if n.endswith(('.jsonl', '.json', '.csv'))])

"""Builds llada2_mini.tar.gz; run at the root of the repository. The partner's files come from commit d3a80d0 (list MINI in scout_run/cu_hai_card/build.py)."""
import gzip, hashlib, importlib.util, io, subprocess, tarfile
from pathlib import Path

HERE = Path('experiments/reach_dev/pool/llada2_mini')
spec = importlib.util.spec_from_file_location('cu', 'experiments/reach_dev/pool/scout_run/cu_hai_card/build.py')
cu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cu)
files = {p: subprocess.run(['git', 'show', f'{cu.COMMIT}:{p}'], capture_output=True, check=True).stdout for p in cu.MINI}
files |= {p: (HERE / p).read_bytes() for p in ('go.py', 'PREREG_MINI.md')}
files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {p}\n' for p, b in sorted(files.items())).encode()
raw = io.BytesIO()
with tarfile.open(fileobj=raw, mode='w') as t:
    for p, b in sorted(files.items()):
        i = tarfile.TarInfo('llada2_mini/' + p)
        i.size, i.mode, i.mtime = len(b), 0o644, 1798500000
        t.addfile(i, io.BytesIO(b))
data = gzip.compress(raw.getvalue(), mtime=0)
(HERE / 'llada2_mini.tar.gz').write_bytes(data)
print(len(files), 'files', len(data), 'bytes', hashlib.sha256(data).hexdigest())

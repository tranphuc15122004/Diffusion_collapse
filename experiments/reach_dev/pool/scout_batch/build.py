"""Build reproducible GPU bundle over the archived B200 code, without changing any existing experiment."""
import gzip,hashlib,io,tarfile
from pathlib import Path
D=Path(__file__).resolve().parent
BASE=D.parent/'qampari/openfirst_main.tar.gz'
NAME='scout_b200'
def sha(b): return hashlib.sha256(b).hexdigest()
assert sha(BASE.read_bytes())=='e79f2dd729456c4886ec47e72c169a47f70b408cebe1218942b024abf86967d5'
with tarfile.open(BASE) as t:
    files={m.name.split('/',1)[1]:t.extractfile(m).read() for m in t if m.isfile()}
del files['SHA256SUMS']
for k in list(files):
    if k.endswith(('.md','old_cells.jsonl.gz','infinity_chat100.jsonl')) or k.startswith('experiments/reach_dev/pool/qampari/') and k.rsplit('/',1)[1] not in ('questions.py','plan.py','__init__.py'):
        del files[k]
files['HUONG_DAN.md']=(D/'HUONG_DAN.md').read_bytes()
for p in [*D.glob('*.py'),D/'items.jsonl',D/'runs.csv',D/'manifest.csv']:
    if p.name not in ('prepare.py','build.py'):
        files['experiments/reach_dev/pool/scout_batch/'+p.name]=p.read_bytes()
sh=files['run_all.sh'].decode()
sh=sh[:sh.index('# Một lệnh')]+'# SCOUT | Linux B200 | run_all.sh [check|stop]\n'+sh[sh.index('cd "$(dirname'):]
sh=sh.replace('main.log','scout.log').replace('qampari.joint','scout_batch.plan').replace('qampari.run ket_qua_main','scout_batch.run ket_qua_scout')
sh=sh.replace('ket_qua_main/workers.log','ket_qua_scout/workers.log')
sh=sh.replace('if ! alive; then tail','if ! alive && [ "$(cat run.exit 2>/dev/null)" = 0 ]; then tail -n 8 scout.log; exit 0; fi\n  if ! alive; then tail')
a=sh.index('  say "Chưa có môi trường')
b=sh.index('\nfi\nsay "Python:',a)
sh=sh[:a]+'''  say "Thiếu Python CUDA có sẵn. Đặt PYTHON đến môi trường đã chạy B200 (PyTorch CUDA, Transformers 4.51–4.x và requirements.txt)."
  exit 1'''+sh[b:]
sh=sh.replace('if [ "${1:-}" != inside ]; then','''if [ "${1:-}" != inside ]; then
  if [ -n "${1:-}" ]; then echo "bash run_all.sh [check|stop]"; exit 2; fi''')
files['run_all.sh']=sh.encode()
files['SHA256SUMS']=''.join(f'{sha(b)}  {k}\n' for k,b in sorted(files.items())).encode()
out=D/(NAME+'.tar.gz')
with out.open('wb') as f,gzip.GzipFile('',mode='wb',fileobj=f,mtime=0) as g,tarfile.open(fileobj=g,mode='w') as archive:
    for name,data in sorted(files.items()):
        info=tarfile.TarInfo(NAME+'/'+name)
        info.size=len(data)
        info.mode=0o755 if name=='run_all.sh' else 0o644
        archive.addfile(info,io.BytesIO(data))
print(out,sha(out.read_bytes()),len(files))

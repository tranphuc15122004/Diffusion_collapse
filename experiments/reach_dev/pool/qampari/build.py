"""Build a standalone joint archive from the verified remaining-run bundle (run at repository root)."""
import gzip, hashlib, io, json, sys, tarfile
from pathlib import Path

HERE = Path('experiments/reach_dev/pool/qampari')
BASE = HERE.parent/'confirm/openfirst_chay_not.tar.gz'
NAME = 'openfirst_main'

def swap(s, old, new, count=1):
    if s.count(old)!=count:
        raise RuntimeError(f'Unexpected base archive: {old!r}')
    return s.replace(old,new)

def build():
    sys.path.insert(0,str(Path.cwd()))
    from experiments.reach_dev.pool.qampari import joint, questions
    if hashlib.sha256(BASE.read_bytes()).hexdigest()!='f8b8a0fff33ae397558ec4ee54ce07ed95e44c5f0f983a32315e47f86e3f5ac3':
        raise ValueError('Wrong base package')
    for split,digest in questions.RAW.items():
        raw=Path('data/raw/qampari')/split/f'{split}_data.jsonl'
        if hashlib.sha256(raw.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Unverified QAMPARI {split}')
    _,sources,_=joint.prepare()
    finished=HERE.parent/'confirm/ket_qua_b200_2026-12-28/cells.jsonl'
    with finished.open() as f:
        used={joint.key(json.loads(line)) for line in f}
    assert len(used)==11090 and not used.intersection(sources.values())
    with tarfile.open(BASE) as t:
        files={m.name.split('/',1)[1]:t.extractfile(m).read() for m in t if m.isfile()}
    del files['SHA256SUMS']
    shell=files['run_all.sh'].decode().replace('xac_nhan.log','main.log').replace('ket_qua_chay_not','ket_qua_main')
    shell=swap(shell,'experiments.reach_dev.pool.confirm.run','experiments.reach_dev.pool.qampari.run')
    shell=swap(shell,'PID=run_all.pid', '''PID=run_all.pid
verify() {
  if command -v sha256sum >/dev/null; then sha256sum -c --quiet SHA256SUMS
  else shasum -a 256 -c --quiet SHA256SUMS; fi
}
if [ "$1" = check ]; then
  verify || exit 1
  PYTHONDONTWRITEBYTECODE=1 "${PYTHON:-python3}" -m experiments.reach_dev.pool.qampari.joint
  exit $?
fi''')
    shell=swap(shell,'sha256sum -c --quiet SHA256SUMS && say', 'verify || { say "Lỗi SHA256SUMS. Không chạy."; exit 1; }; say')
    shell=swap(shell,'echo $$ > $PID;', '''exec 9> .run.lock
flock -n 9 || { echo "Đang chạy sẵn."; exit 1; }
echo $$ > $PID;''')
    shell=swap(shell,'while alive; do sleep 2; done; sleep 1; exit  #','while alive; do sleep 2; done; sleep 1; [ "$(cat run.exit 2>/dev/null)" = 0 ]; exit $?  #')
    shell=swap(shell,'echo $$ > $PID;', 'echo 1 > run.exit; echo $$ > $PID;')
    shell=swap(shell,'exit $code','echo "$code" > run.exit; exit $code')
    files['run_all.sh']=shell.encode()
    # No open prompts here. Do not download or require a 3rd model to score closed answers.
    path='experiments/reach_dev/pool/lfcode/b200.py'
    runner=swap(files[path].decode(),", ('scorer', plan.SCORER)",'')
    runner=swap(runner,"(*plan.TWO, 'scorer')","plan.TWO",2)
    files[path]=runner.encode()
    files['HUONG_DAN.md']=(HERE/'HUONG_DAN.md').read_bytes()
    for p in [*HERE.glob('*.py'),HERE/'PREREG_QAMPARI.md',HERE/'questions.jsonl']:
        if p.name!='build.py':
            files[str(p)]=p.read_bytes()
    files['SHA256SUMS']=''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n,b in sorted(files.items())).encode()
    out=HERE/(NAME+'.tar.gz')
    with out.open('wb') as f, gzip.GzipFile('',mode='wb',fileobj=f,mtime=0) as z,tarfile.open(fileobj=z,mode='w') as t:
        for n,b in sorted(files.items()):
            info=tarfile.TarInfo(NAME+'/'+n)
            info.size,info.mode=len(b),0o755 if n.endswith('.sh') else 0o644
            t.addfile(info,io.BytesIO(b))
    print(out,len(files),'files',hashlib.sha256(out.read_bytes()).hexdigest())

if __name__=='__main__':
    build()

"""Reproducible Linux bundle from the frozen gop3 backbones. Run from repository root."""
import gzip,hashlib,io,json,sys,tarfile
from pathlib import Path
from .dataset import N,prompts
from .plan import SEEDS

HERE=N/'rift'
FROZEN='b3d5f6175d21e0f6342b48386bc9f20ad42bb51382906fb5d1fbdefdb89d30c9'
sha=lambda b:hashlib.sha256(b).hexdigest()
def files():
    path=N/'b200/b200_gop3.tar.gz'
    if sha(path.read_bytes())!=FROZEN:raise ValueError('wrong base archive')
    with tarfile.open(path) as t:
        fs={m.name.split('/',1)[1]:t.extractfile(m).read() for m in t if m.isfile()}
    for n in list(fs):
        if n.startswith(str(N/'b200')+'/') or n.endswith('.jsonl') or n=='SHA256SUMS':del fs[n]
    for name in ('__init__','plan','order','search','engine','run','pack','paired','b200_work','checkpoint'):
        p=HERE/(name+'.py');fs[str(p)]=p.read_bytes()
    for d,v in prompts().items():
        assert d in SEEDS and all(set(r)=={'id','query' if d in ('inftest','open') else 'question'} for r in v)
        fs[d+'_prompts.jsonl']=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in v).encode()
    s=fs['run_all.sh'].decode().replace('ket_qua_gop3','ket_qua_rift').replace('next.b200.','next.rift.')
    modes=(HERE/'modes.sh').read_text().replace('@OUT@','ket_qua_rift').replace('@PHASE@','rift')
    s=s.replace('P=\nPID=',modes+'\nP=\nPID=',1)
    s=s.replace('echo 1 > run$P.exit;', 'echo "$BRANCH_MODE" > .mode; echo 1 > run$P.exit;')
    s=s.replace('Đang chạy sẵn, chỉ hiện log.', 'Đã chạy $(cat .mode). Chỉ theo dõi log. Muốn đổi chế độ, đợi kết thúc hoặc dùng stop.')
    s=s.replace('[check|stop]','[smoke|fast|full|check|stop|status|pack]')
    assert s.count('next.rift.')==3 and 'BRANCH_MODE' in s
    fs['run_all.sh']=s.encode()
    fs['HUONG_DAN.md']=(HERE/'B200.md').read_bytes()
    fs['SHA256SUMS']=''.join(f'{sha(b)}  {n}\n' for n,b in sorted(fs.items())).encode()
    return fs

def build(folder):
    fs=files()
    target=Path(folder)/'b200_rift.tar.gz'
    with target.with_suffix('.tmp').open('wb') as f,gzip.GzipFile('',mode='wb',fileobj=f,mtime=0) as z,tarfile.open(fileobj=z,mode='w') as t:
        for n,b in sorted(fs.items()):
            i=tarfile.TarInfo('b200_rift/'+n);i.size=len(b);i.mode=0o755 if n.endswith('.sh') else 0o644
            t.addfile(i,io.BytesIO(b))
    target.with_suffix('.tmp').replace(target)
    print(target,target.stat().st_size,sha(target.read_bytes()))
    print('protocol',sha(fs['SHA256SUMS']))
if __name__=='__main__':build(sys.argv[1] if len(sys.argv)>1 else HERE)

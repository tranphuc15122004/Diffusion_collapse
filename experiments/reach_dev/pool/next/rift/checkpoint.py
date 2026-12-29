import fcntl,hashlib,json,math,os,sys
from pathlib import Path
from .plan import SEEDS,arms

def key(r):
    return tuple(r[k] for k in ('model','data','arm','seed','id'))

def validate(r):
    d=r['data']
    if set(r['results'])!=set(arms(d)) or r['timing_seed']!=SEEDS[d][0]:
        raise ValueError('wrong arms or seed')
    for arm,v in r['results'].items():
        if not all(v['cost'][k]>0 for k in ('calls','rows','tokens')):raise ValueError('empty measurement')
        if not 0<v['seconds']<math.inf or set(v['drafts'])!=set(map(str,SEEDS[d])):
            raise ValueError('timing or seeds')
        for t in v['drafts'].values():
            if not isinstance(t,list) or len(t)!=8 or not all(isinstance(s,str) for s in t):
                raise ValueError('bad drafts')
        if v['route']=='tree':
            q=v['q']
            if not 2<=len(v['kept'])<=16 or len(v['kept'])!=len(q) or not abs(sum(q)-1)<.001 or not all(0<=p<=1 for p in q):
                raise ValueError('invalid distribution')
            if arm in ('rift','delete','prefix77') and (v['acc_proxy']+1e-8<v['acc_floor'] or v['div_after']+1e-8<v['div_before']):
                raise ValueError('proxy guard failed')
        if 'search_rows' in v:
            cap={'prefix96':96,'prefix77':77}.get(arm,77)
            if v['search_rows']>cap or len(v['pool'])>24: raise ValueError('over budget')

def stamp():
    return hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest()

def resume(out,repair=False):
    from . import order
    marker,data=out/'package.sha256',out/'cells.jsonl'
    if (marker.exists() and marker.read_text().strip()!=stamp()) or (data.exists() and not marker.exists()):
        raise ValueError('Checkpoint khác phiên bản')
    wanted=set(sum(order.WHOLE.values(),[]));seen=set()
    if data.exists():
        with data.open('rb+' if repair else 'rb') as f:
            while True:
                start=f.tell(); line=f.readline()
                if not line:break
                if not line.endswith(b'\n'):
                    if repair:f.truncate(start)
                    break
                r=json.loads(line);validate(r);k=key(r)
                if k not in wanted or k in seen:raise ValueError(k)
                seen.add(k)
    return seen

def main(folder,action):
    from . import order,pack
    out=Path(folder)
    if action=='pack':
        guard=open('.run.lock','a')
        try: fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Đang chạy. Dùng status.')
    saved=resume(out)
    for d,group in order.WHOLE.items():
        print(d,len(set(group)&saved),'/',len(group))
    print(len(saved),'/',sum(map(len,order.WHOLE.values())),'| BGE-M3:',(out/'sims.json').exists())
    if action=='pack' and saved:pack.main(out)
if __name__=='__main__': main(*sys.argv[1:])

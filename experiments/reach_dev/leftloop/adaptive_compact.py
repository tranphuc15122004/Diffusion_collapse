"""Evaluate repeated identical rows once in eval mode. Never pool trajectories.
The inverse index is applied BEFORE scoring positions or drawing any tokens.
"""
import torch,hashlib,time,traceback
from types import SimpleNamespace
from pathlib import Path
class Compact:
    def __init__(self,model):
        assert not model.training
        self.model=model
        self.device=model.device
        self.calls=[]
    def __call__(self,x,attention_mask,use_cache):
        assert attention_mask is None and not use_cache
        # A batch contains just one prompt. Keys include the entire prompt.
        uni,back=torch.unique(x,dim=0,return_inverse=True)
        self.calls.append(len(uni))
        # Preserve BF16 kernel geometry of the reference 8-draw batch.
        if len(uni)%8:
            uni=torch.cat((uni,uni[:1].expand(8-len(uni)%8,-1)))
        # Process exactly eight rows per forward. Larger multiples of eight
        # can still change BF16 reduction order near a position tie.
        blocks=[self.model(part,attention_mask=None,use_cache=False).logits[:,-64:].clone()
                for part in uni.split(8)]
        return SimpleNamespace(logits=torch.cat(blocks).index_select(0,back))

def run():
    from . import adaptive_gpu as g
    original=g.batch
    tag=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    def compact(model,tok,proto,role,item,s,j,names,fast):
        use_compact=len(names)>1
        worker=Compact(model) if use_compact else model
        rows,dt=original(worker,tok,proto,role,item,s,j,names,True if use_compact else fast)
        if use_compact:
            try:g.verify(rows,s,j)
            except AssertionError as e:
                print('STANDARD_BATCH',s,j,e,flush=True)
                rows={};dt=0.
                for a in names:
                    single,elapsed=original(model,tok,proto,role,item,s,j,[a],False)
                    rows.update(single)
                    dt+=elapsed
                use_compact=False
        for r in rows.values():
            r['compute']=dict(compact=use_compact,source=tag,rows=worker.calls if use_compact else [])
        if use_compact:
            print('MODEL_ROWS',s,j,sum(worker.calls),'of',len(names)*8*32,flush=True)
        return rows,dt
    g.batch=compact
    try:g.main()
    except BaseException:
        g.snap('FAILED',error=traceback.format_exc()[-1200:])
        raise
if __name__=='__main__':run()

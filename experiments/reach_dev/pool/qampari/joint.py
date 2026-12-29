"""Single schedule for the four outstanding CoverageQA levels and both QAMPARI levels."""
import hashlib
from pathlib import Path
from experiments.reach_dev.pool.confirm import plan as cov
from experiments.reach_dev.pool.qampari import plan as q

base = q.base
# Token position=1 for both pinned tokenizers despite word position>1. Checked again on GPU.
FIRST = {'538__wikitables_simple__dev', '609__wikidata_simple__dev', '741__wikidata_simple__test'}
LEVELS = [x for x in cov.LEVELS if cov.code(x[0]) in ('S','S2','F','T')] + q.LEVELS
SIZES = {'S':1140, 'S2':760, 'F':380, 'T':760, 'Q2':1364, 'Q1':4864}
FIELDS = ('model','data','arm','seed','id')
def key(r):
    return tuple(r[k] for k in FIELDS)

def prepare():
    """Logical preregistered cells and physically unique jobs. No changes to the prompts or seeds."""
    if hashlib.sha256(Path(q.FILE).read_bytes()).hexdigest() != 'a9030743af63d36c58e8e1235336647740af0e17b6f24b15e8edac37539b807b':
        raise ValueError('QAMPARI questions changed')
    groups = {d:[r['id'] for r in q.questions(d)] for d in (q.SHARED,q.SIMPLE)}
    groups[cov.SENT] = groups[cov.COV] = base.ids(cov.COV)
    shared = set(groups[q.SHARED])
    if len(shared)!=86 or len(shared.intersection(groups[q.SIMPLE]))!=34 or not FIRST <= shared:
        raise ValueError('QAMPARI split mismatch')
    logical, sources, physical = {}, {}, {}
    for title, parts in LEVELS:
        level = cov.code(title)
        jobs = [(m,d,a,s,i) for models,datasets,arms,seeds in parts for s in seeds
                for d in datasets for i in groups[d] for a in arms.split() for m in models]
        logical[level] = jobs
        physical[level] = []
        for k in jobs:
            m,d,a,s,i = k
            source = k
            if d==q.SIMPLE and i in shared and a in ('det_post','openfirst'):
                source = (m,q.SHARED,a,s,i)
            elif d==q.SHARED and a=='own' and i in FIRST:
                source = (m,d,'hot0',s,i)
            if source==k:
                physical[level].append(k)
            elif source not in sources or sources[source]!=source:
                raise ValueError(f'Unexpected dependency {source}')
            sources[k] = source
    if {k:len(v) for k,v in physical.items()}!=SIZES or len(sources)!=9416 or len(set(sources.values()))!=9268:
        raise ValueError('Unexpected run size')
    return logical, sources, physical

def install():
    if getattr(base,'_openfirst_joint',False):
        return
    _, _, physical = prepare()
    base.MODELS = {m:base.MODELS[m] for m in base.TWO}
    base._openfirst_joint = True
    base.LEVELS, base.TIMED, base.cost = LEVELS, cov.CLOCK, cov.cost
    base.cells = lambda: [list(c) for c in physical.values()]

def timing_keys():
    models, arms, sizes = cov.CLOCK
    return {(m,d,a,1,i) for m in models for d,n in sizes.items()
            for i in sorted(base.ids(d))[:n] for a in arms.split()}

if __name__=='__main__':
    logical, sources, physical = prepare()
    seconds = 0
    for k, jobs in physical.items():
        t = sum(cov.cost(*c[:3]) for c in jobs)/3.2
        seconds += t
        print(f'{k}: {len(jobs)} ô chạy, {len(logical[k])-len(jobs)} ô dùng chung, ước tính {t/60:.0f} phút')
    print(f'{len(set(sources.values()))} ô, {len(timing_keys())} ô đo giờ riêng. Khoảng {seconds/60:.0f} phút trước khi cộng thời gian nạp mô hình, tự kiểm và đo giờ.')

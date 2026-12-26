"""the locked criteria on closed questions, read from the complete LLaDA cells"""
import json, gzip, sys, collections
import numpy as np
from experiments.reach_dev.pool.lfcode.final import read, interval
from experiments.reach_dev.pool.m3lf.analyze import acc, rec, equal, grp
D=collections.defaultdict(dict)
for r in read(sys.argv[1:]): D[r['arm'],r['prompt_mode']][r['id']]=r
M=('unified_fewshot','chat_template'); full=set.intersection(*(set(v) for v in D.values())); print('questions with every arm and prompt:',len(full))
def d(a,b,f,modes=M): return interval(np.array([np.mean([f(D[a,m][q])-f(D[b,m][q]) for m in modes]) for q in sorted(full)]))
s=lambda x:'%+.2f [%+.2f, %+.2f]'%x
A,R=d('open','lfstart2',acc),d('open','lfstart2',rec); print('N1',bool(R[1]>0 and A[0]>=-2 and A[1]>=-4),'accuracy',s(A),'recall',s(R))
ok=True
for b in ('egi_paper','tlc_off32','m3','det'):
    A,R=d('open',b,acc),d('open',b,rec); one=[d('open',b,rec,(m,)) for m in M]; g=bool(R[1]>0 and all(o[1]>0 for o in one) and A[1]>=-3); ok&=g
    print('N2',b,g,'| recall',s(R),'few',s(one[0]),'chat',s(one[1]),'| accuracy',s(A), '| partner A3-type margin on accuracy', 'ok' if A[1]>=-3 else 'not shown')
print('N2 overall',ok); A=d('open','egi_paper',acc); print('N3',bool(A[1]>0),s(A)); L=True
for b in ('det','m3','tlc_off32'):
    A,R=d('lfstart2',b,acc),d('lfstart2',b,rec); g=bool(R[1]>0 and A[1]>=-3); L&=g; print('L1',b,g,'recall',s(R),'accuracy',s(A))
print('L1 overall',L)

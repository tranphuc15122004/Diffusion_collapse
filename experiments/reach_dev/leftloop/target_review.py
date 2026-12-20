"""Run after the last one-seed screen on Colab. Check conditions on unrounded values."""
from pathlib import Path
import json,csv,hashlib,tarfile
import numpy as np

def review():
    base=Path('/content/pac18')
    root=base/'lf19'
    out=root/'screen_review'
    out.mkdir(exist_ok=True)
    plans=['targets','targets2','targets3','targets4']
    records=[]
    promote={}
    influence=[]
    seen=set()
    comparison={}
    for phase in plans:
        d=root/phase
        cfg=json.loads((d/'config.json').read_text())
        assert cfg['plan']['seeds']==[404]
        cells=sorted((d/'cells').glob('*.json'))
        assert len(cells)==240 and all(p.name.startswith('404_') for p in cells)
        print(phase,hashlib.sha256(b''.join(p.read_bytes() for p in cells)).hexdigest())
        a=json.loads((d/'analysis/audit.json').read_text())['current']
        assert a['n']==30 and a['seeds']==[404]
        for b in ['det','egi','tlc10','LFstart2','LFrise']:
            score=[a['arms'][b][k][0] for k in ('acc','rec','groups')]
            assert comparison.setdefault(b,score)==score
        for name,spec in cfg['plan']['arms'].items():
            assert name not in seen
            seen.add(name)
            z=a['arms'][name]
            v=a['pairs'][name]
            det,egi,tlc=[v[b] for b in ('det','egi','tlc10')]
            ok=det['rec'][0]>0 and det['acc'][1]>=-.03
            eh=egi['eq'][0]>1e-10
            rec=tlc['rec'][0]>1e-10
            if ok and eh and rec:promote[name]=spec
            rows=sorted(det['per_prompt'])
            pairs=np.array([[100*det['per_prompt'][q][0],egi['per_prompt'][q][2],100*tlc['per_prompt'][q][1]] for q in rows])
            loo=(pairs.sum(0)-pairs)/(len(rows)-1)
            for i,q in enumerate(rows):
                influence.append([phase,name,q,*pairs[i],*loo[i]])
            if eh and rec:
                print(name,'min EH without one',rows[loo[:,1].argmin()],round(loo[:,1].min(),5),
                      'worst accuracy',rows[pairs[:,0].argmin()],pairs[:,0].min())
            records.append([phase,name,100*z['acc'][0],100*z['rec'][0],z['groups'][0],100*det['acc'][0],100*det['acc'][1],
                egi['eq'][0],100*tlc['rec'][0],ok,eh,rec,ok and eh and rec,egi['large'][3],egi['other28'][3],100*tlc['other28'][2],z['first_step']])
    v=np.array([r[6:9] for r in records])
    frontier=[not np.any(np.all(v>=row,axis=1)&np.any(v>row,axis=1)) for row in v]
    with (out/'screen.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('round arm accuracy recall groups dAcc_Det low95_Det dEH_EGI dRecall_TLC10 A3 EH_ok Recall_ok PASS EH_large EH_minus_two dRecall_minus_two first_write_t pareto'.split())
        for i,row in enumerate(records):w.writerow(row+[frontier[i]])
    summary={'candidates':len(seen),'A3':sum(r[9] for r in records),'EH':sum(r[10] for r in records),'Recall':sum(r[11] for r in records),
        'both_EH_and_Recall':sum(r[10] and r[11] for r in records),'PASS':list(promote),'frontier':[r[1] for i,r in enumerate(records) if frontier[i]]}
    (out/'summary.json').write_text(json.dumps(summary))
    with (out/'influence.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('round arm id dAcc_Det dEH_EGI dRec_TLC10 without_id_dAcc without_id_dEH without_id_dRec'.split())
        w.writerows(influence)
    print(summary)
    if promote:
        (out/'targets_three.json').write_text(json.dumps(dict(phase='targets_three',seeds=[505,606],
            aggregate={'three':[404,505,606]},arms=promote),indent=2))
    with tarfile.open(base/'lf_screen_review.tar.gz','w:gz') as bundle:bundle.add(out,arcname='screen_review')
review()

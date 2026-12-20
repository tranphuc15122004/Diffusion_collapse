"""Choose before reading any fresh model output. Used only on Colab."""
import csv,json,sys
from pathlib import Path
from .adaptive_screen import save,archive

def eligible(r):
    return (r['gate']==r['stable']=='True' and float(r['expLo'])>=-3 and
            min(float(r[k]) for k in ('minEH','minR'))>0 and int(r['pass7'])>=6 and
            float(r['pass_rate'])>=.40 and int(r['changed'])>0 and
            float(r['freeLoss'])-float(r['loss'])>=.1 and float(r['gainAcc'])>=-1.e-9)
def choose(first):
    d=Path(f'risk_review{first}');dest=Path(f'risk_picks{first}');dest.mkdir(exist_ok=True)
    stages=[int(r['stage']) for r in csv.DictReader((d/'summary.csv').open())]
    choices={};chosen=[];seen=set()
    names={42:'Spread',43:'Peak',44:'Fragile',45:'Past',46:'Initial',47:'Overlap'}
    for stage in stages:
        file=d/f'stress{stage}.csv'
        if not file.exists():continue
        pool=[r for r in csv.DictReader(file.open()) if eligible(r)]
        for mode in ('Safe','Cover'):
            opts=[r for r in pool if r['path'] not in seen]
            if not opts:break
            if mode=='Safe':
                key=lambda r:(float(r['loss100'])<float(r['freeLoss100']),int(r['pass7']),float(r['pass_rate']),float(r['expLo']))
            else:
                key=lambda r:(min(float(r['minEH'])/.07,float(r['minR'])/.4),float(r['pass_rate']))
            best=max(opts,key=key);seen.add(best['path'])
            name=mode+names.get(stage,str(stage))
            choices[name]=[stage+200,int(best['i'])]
            chosen.append(dict(arm=name,**best))
    assert len(choices)<=12
    (dest/'choices.json').write_text(json.dumps(choices,indent=2))
    if chosen:save(dest/'selected.csv',chosen)
    archive(dest);print(choices)
if __name__=='__main__':choose(int(sys.argv[1]))

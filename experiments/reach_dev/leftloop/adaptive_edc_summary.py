"""Final audit of the EDC promotion and selection gap. Colab only."""
import csv,json,numpy as np
from scipy.stats import rankdata
from pathlib import Path
from .adaptive_screen import save,archive,read

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def main():
    dest=Path('edc_final');dest.mkdir(exist_ok=True)
    root=Path('lf19')
    names=[];partners={};sel={};allarms={}
    for j,n in [(7,8),(8,13)]:
        p=root/f'targets_adaptive{j}'
        plan=read(p/'config.json')['plan']
        assert read(p/'progress.json')==dict(state='DONE',phase=p.name,matched404=n*30,n=n*60,total=n*60)
        assert len(plan['arms'])==n and plan['seeds']==[505,606]
        assert len(read(p/'controls.json'))==90 and all(v['match'] for v in read(p/'controls.json').values())
        sel.update(read(root/(p.name+'_dev')/'selection.json'))
        names+=list(plan['arms'])
        allarms.update(plan['arms'])
        for r in rows(p/'analysis/partners.csv'):
            if r['arm'] in plan['arms']:partners[r['set'],r['arm']]=r
    assert len(names)==len(set(names))==21
    base=Path('clock_report8')
    obs={(r['split'],r['arm']):r for r in rows(base/'all.csv')}
    assert all(obs['screen404',a]['gate']=='True' and all(np.isclose(float(obs['screen404',a][k]),float(sel[a][u])) for k,u in [('accuracy','acc'),('recall','rec'),('dEH_egi','eh'),('loAcc_det','lo')]) for a in names)
    out=[];curves=[];corr=[]
    for tag in ['screen404','new505','new606','current','three']:
        rs=[obs[tag,a] for a in names]
        passed=[r['arm'] for r in rs if r['gate']=='True']
        out.append(dict(split=tag,total=len(rs),A3=sum(r['A3']=='True' for r in rs),
            recall=sum(float(r['dRec_tlc10'])>1e-10 for r in rs),eh=sum(float(r['dEH_egi'])>1e-10 for r in rs),
            triple=sum(partners[tag,a]['triple_both']=='True' for a in names),gate=len(passed),passed='|'.join(passed)))
        curves.extend(rs)
    for key in ['accuracy','recall','dEH_egi','loAcc_det']:
        a=np.array([float(obs['screen404',name][key]) for name in names])
        b=np.array([float(obs['current',name][key]) for name in names])
        corr.append(dict(metric=key,screen404=a.mean(),replication=b.mean(),gap=(b-a).mean(),
                         rankCorrelation=np.corrcoef(rankdata(a.round(9)),rankdata(b.round(9)))[0,1]))
    rate=np.array([float(sel[n]['pass_rate']) for n in names])
    for key in ['dEH_egi','dRec_tlc10','loAcc_det']:
        b=np.array([float(obs['current',name][key]) for name in names])
        corr.append(dict(metric='stress_vs_'+key,screen404=rate.mean(),replication=b.mean(),gap=None,
                         rankCorrelation=np.corrcoef(rankdata(rate),rankdata(b.round(9)))[0,1]))
    save(dest/'counts.csv',out);save(dest/'replication.csv',corr);save(dest/'arms.csv',curves)
    save(dest/'partners.csv',[partners[z['split'],z['arm']] for z in curves])
    archive(dest);print(out)
if __name__=='__main__':main()

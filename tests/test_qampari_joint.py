"""CPU tests. No real generations. ROOT can point to a fresh unpacked B200 package."""
import gzip, os, sys, json, subprocess, tarfile, hashlib
from pathlib import Path
import pytest
ROOT=Path(os.environ.get('ROOT') or Path(__file__).resolve().parents[1]).resolve()
sys.path.insert(0,str(ROOT))
from experiments.reach_dev.pool.qampari import joint,plan,questions

def check(name):
    import test_position_runs as tiny
    tiny.Net.get_input_embeddings = lambda self:self.e
    tiny.fake(name)
    from experiments.reach_dev.pool.qampari import arms
    from experiments.reach_dev.pool.lfcode import b200_arms,run_night
    arms.install()
    kit=b200_arms.setup(name,'nowhere')
    q1={r['id']:r for r in run_night.load(plan.SIMPLE)}
    q2={r['id']:r for r in run_night.load(plan.SHARED)}
    assert len(q1)==500 and len(q2)==86 and len(q1.keys()&q2.keys())==34
    for i in q1.keys()&q2.keys():
        assert q1[i]==q2[i]
    i=next(i for i in q1 if i in q2 and i not in joint.FIRST and arms.place(arms.parting(kit.tok,q2[i]['answers']))>1)
    def gen(d,a,item):
        r=b200_arms.generate(kit,item,909,a,d)
        assert (r['arm'],r['data'])==(a,d) and len(r['groups'])==len(r['texts'])==8
        return r
    old={}
    for a in ('openfirst','det_post','daedal','tlc_off32','egi_paper'):
        old[a]=gen(plan.SIMPLE,a,q1[i])
    for a in ('lead','hot0','own','openfirst','det_post'):
        r=gen(plan.SHARED,a,q2[i])
        assert 'parting' in r and len(r['prefix_hits'])==8
        if a in old:
            assert r['ids']==old[a]['ids']
        if a=='own':
            b=arms.place(r['parting'])
            assert b>1 and r['ids']==gen(plan.SHARED,f'hot{b-1}',q2[i])['ids']
    dev=run_night.load('dev50')[0]
    gen('dev50','own',dev)
    gen('dev50','listonly',dev)
    for a in ('lead','hot0','hota','openfirst','det_post','egi_paper','egi_check'):
        gen('covsentence',a,run_night.load('covsentence')[0])
    for a in ('fork','blind1','seen32'):
        gen('covtest',a,run_night.load('covtest')[0])

@pytest.mark.parametrize('name',['llada','dream'])
def test_joint_arms(name):
    r=subprocess.run([sys.executable,str(Path(__file__).resolve()),name],cwd=ROOT,
                     env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1'),capture_output=True,text=True)
    assert not r.returncode,r.stderr[-2600:]

def test_plan(monkeypatch):
    monkeypatch.chdir(ROOT)
    logical,src,physical=joint.prepare()
    assert len(set(src.values()))==9268 and len(src)==9416 and len(joint.timing_keys())==48
    assert len(set(k for jobs in physical.values() for k in jobs))==9268
    assert sum(k!=v for k,v in src.items())==148
    assert set(physical)=={'S','S2','F','T','Q1','Q2'}
    assert all(s[0]==k[0] and s[3:]==k[3:] for k,s in src.items())
    assert all((r['kind'].endswith('_simple') and r['part']=='test') for r in plan.questions(plan.SIMPLE))
    for d in (plan.SIMPLE,plan.SHARED):
        for r in plan.questions(d):
            seen=set()
            for g in r['answers']:
                names={questions.plain(x) for x in g}
                assert names and '' not in names and not seen&names
                seen.update(names)

def test_report(tmp_path,monkeypatch):
    monkeypatch.chdir(ROOT)
    from experiments.reach_dev.pool.qampari import b200_report as rep
    from experiments.reach_dev.pool.lfcode import b200, night_tables
    monkeypatch.setattr(rep,'B',100)
    monkeypatch.setattr(night_tables,'B',100)
    logical,src,physical=joint.prepare()
    # Generated fixtures only, separate temporary directory, no research data files modified.
    refs={i['id']:i for d in [plan.SHARED,plan.SIMPLE] for i in plan.questions(d)}
    def make(k):
        m,d,a,s,i=k
        v=[0,1]*4 if a in ('openfirst','own') else [0]*8
        r=dict(zip(joint.FIELDS,k),groups=v,texts=['']*8,gold_count=len(refs[i]['answers']) if i in refs else 4)
        if i in refs:r.update(usual=[0]*8)
        if d==plan.SHARED:r.update(parting={'1' if i in joint.FIRST else '2':10},prefix_hits=[True]*8)
        return r
    rows=[make(k) for cells in physical.values() for k in cells]
    path=tmp_path/'cells.jsonl'
    with path.open('w') as f:
        for r in rows[:-1]:f.write(json.dumps(r)+'\n')
        f.write('{"model":')
    run=b200.Run(tmp_path)
    assert len(run.done('cells.jsonl'))==9267
    rep.main(tmp_path)
    last=rows[-1]['model']
    assert 'tests' not in json.loads((tmp_path/'qampari.json').read_text())['Q1'][last]
    with path.open('a') as f:f.write(json.dumps(rows[-1])+'\n')
    assert run.done('cells.jsonl')==set(src.values())
    with (tmp_path/'timing.jsonl').open('w') as f:
        for k in joint.timing_keys():
            f.write(json.dumps(dict(zip(joint.FIELDS,k),seconds=1,cost=dict(sequences=200)))+'\n')
    rep.main(tmp_path)
    q=json.loads((tmp_path/'qampari.json').read_text())
    for m in ('llada','dream'):
        assert q['Q1'][m]['exact']['n']==500 and q['Q2'][m]['exact']['n']==83
        assert q['Q2'][m]['exact']['gaps']['own-lead']['#Ans']==[1,1,1]
        assert q['Q2'][m]['usual']['gaps']['own-lead']['#Ans']==[0,0,0]
        assert all(q['Q2'][m]['tests'].values()) and not q['Q1'][m]['tests']['H-Q1-3']
    assert json.loads((tmp_path/'status.json').read_text())['complete']
    with tarfile.open(tmp_path/(tmp_path.name+'.tar.gz')) as t:
        assert 'BANG_MAIN.md' in t.getnames()
        assert len(gzip.decompress(t.extractfile('cells_slim.jsonl.gz').read()).splitlines())==9268

if __name__=='__main__':check(sys.argv[1])

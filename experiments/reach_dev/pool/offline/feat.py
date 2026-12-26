"""Exploratory: which label-free signal separates correct from wrong head tokens inside the LFstart2 nucleus?
Unit = (question, head token). Label = P(correct | head) over all observed dev/val draws. test_unseen never read."""
import collections, glob, json, pickle
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[2]/'headstrat'
logs = {}
for f in glob.glob(str(H/'headlog/*.json')):
    r = json.load(open(f)); 
    if 'arm' in r: logs[(r['seed'], r['id'], r['arm'])] = (r, f[:-5]+'.npz')
qs = sorted({i for _, i, _ in logs}); seeds = sorted({s for s, _, _ in logs})
man = json.load(open(H.parents[2]/'configs/split_manifest.json'))['splits']['coverageqa']
assert not set(qs) & set(man['test_unseen']), 'test split touched'
table = collections.defaultdict(lambda: [0, 0]); seen=set()
dirs = [H/'cells', H/'headlog'] + [Path(p) for p in glob.glob(str(H.parent/'colab_runs/**/cells'), recursive=True)]
for d in dirs:
    for f in glob.glob(f'{d}/*.json'):
        r = json.load(open(f))
        if r.get('id') not in qs or 'ids' not in r or 'groups' not in r: continue
        k=(r['id'],r.get('seed'),r.get('arm'),json.dumps(r['ids'][0][:4]),json.dumps(r['ids'][-1][:4]))
        if k in seen: continue
        seen.add(k)
        for ids, g in zip(r['ids'], r['groups']):
            t = table[(r['id'], ids[0])]; t[0] += g is not None; t[1] += 1
EPS = 1e-6
def law(z, step, d):
    return dict(zip(z['ids'][step, d].tolist(), z['raw'][step, d].astype(float).tolist()))
glob_prior = collections.Counter()
step0 = {}
for q in qs:
    z = np.load(logs[(seeds[0], q, 'lfstart2')][1]); step0[q] = law(z, 0, 0)
    for t, p in step0[q].items(): glob_prior[t] += p/len(qs)
rows = []
for q in qs:
    L = {a: [np.load(logs[(s, q, a)][1]) for s in seeds] for a in ('lfstart2','det','tlc10','egi','prefix17')}
    commits = {a: [(z, d, int(np.nonzero(z['masked'][:, d])[0].max())) for z in L[a] for d in range(8)] for a in L}
    at = {a: [law(z, c, d) for z, d, c in commits[a]] for a in L}
    nuc = collections.Counter()
    for z, d, c in commits['lfstart2']:
        for t, p in zip(z['ids'][c, d].tolist(), z['sample'][c, d].tolist()):
            if p > 0: nuc[t] += p/16
    path = {}
    for z, d, c in commits['lfstart2']:
        for s in range(c+1):
            l = law(z, s, d)
            for t in nuc: path.setdefault(t, []).append(np.log(l.get(t, EPS)+EPS))
    mode = max(nuc, key=nuc.get)
    for t, w in nuc.items():
        n = table.get((q, t))
        if not n or n[1] < 2: lab, cnt = None, 0
        else: lab, cnt = n[0]/n[1], n[1]
        g = lambda a: float(np.mean([np.log(l.get(t, EPS)+EPS) for l in at[a]]))
        ps = np.array([np.log(l.get(t, EPS)+EPS) for l in at['lfstart2']])
        others = max(glob_prior[t]-step0[q].get(t,0)/len(qs), 0)+1e-5
        rows.append(dict(q=q, t=t, w=w, mode=t==mode, lab=lab, n=cnt, lp=g('lfstart2'), lp0=float(np.log(step0[q].get(t,EPS)+EPS)),
            ldet=g('det'), ltlc=g('tlc10'), legi=g('egi'), lpre=g('prefix17'), sd=float(ps.std()), mn=float(ps.min()), psd=float(np.std(path[t])),
            innuc=float(np.mean([l.get(t,0)>0 for l in at['lfstart2']])), pmi=float(np.log(step0[q].get(t,EPS)+EPS)-np.log(others))))
pickle.dump(rows, open('rows.pkl','wb'))
R=[r for r in rows if r['lab'] is not None]
print('questions',len(qs),'heads in nucleus',len(rows),'labelled',len(R),'mass labelled %.3f'%(sum(r['w'] for r in R)/sum(r['w'] for r in rows)))
print('label spread', collections.Counter(round(r['lab'],1) for r in R))

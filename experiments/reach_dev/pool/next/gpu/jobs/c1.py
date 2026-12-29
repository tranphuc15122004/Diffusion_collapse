"""Half A, one question after the other in an order that depends on its id alone. For each: real drafts of the locked SCOUT (with its table) and of the two light versions, all with their time; the tree of answers; the judgements
of every list. Prompts only: the reference answers are not on this machine. PART: which questions."""
import hashlib, json, time
from pathlib import Path
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, method as M, write as W
from experiments.reach_dev.pool.qampari.plan import ASK
SEED, DATA, PART, DEEP = 1402, 'dev50', (0, 75), 112

def names(texts):
    out = {}
    for t in texts:
        if B.key(t): out.setdefault(B.key(t), t)
    return out

@torch.inference_mode()
def one(kit, r, SEED=SEED):
    item = dict(id=r['id'], split='dev', dataset='coverageqa', question=f"{r['question']} {ASK}"); clean = lambda t: t.strip().rstrip('.') or '-'; clock = [time.time()]
    def lap(): clock.append(time.time()); return round(clock[-1] - clock[-2], 3)
    row = W.draft(kit, item, SEED, DATA, None); t1 = lap(); o = row['options']; new, more = {}, row['kind'] == 'decided'  # more: one certain token, which SCOUT does not test
    for name, rule in (('light', M.LIGHT), ('fast', M.FAST)):
        t, used = M.table(kit, item, DATA, rule); took = lap()  # None: the locked SCOUT answers, with the drafts above; its own test is not read twice, a tree without two answers comes on top
        new[name] = dict(kind='scout', rows=used, seconds=round(t1 + took * bool(used or more), 3)) if t is None else dict({k: v for k, v in W.straight(kit, item, SEED, t).items() if k != 'ids'}, rows=t.rows, table=t.note, seconds=round(took + lap(), 3))
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; net = B.Net(kit.model); short, root, known, test, _ = M.begin(kit, item['question'], prompt, run.SIZE[DATA][0])
    tree, ends, rounds = B.grow(net, prompt, root, DEEP, known, kit.tok, (16, 32)); t2 = lap(); said = [clean(t) for t in o['said']]  # the rows of the test are known, as in the method
    a1 = dict(id=r['id'], model=kit.name, kind=row['kind'], short=short, scout=dict(tokens=o['tokens'], p=o['p'], said=said, odds=o['odds'], w=o['w'], rows=row['look_rows']), more=dict(tokens=[], p=[], said=[]), tree=[dict(f, text=clean(kit.tok.decode(f['ids'])), logp=round(f['logp'], 4)) for f in tree], ends=ends, rounds=rounds, test=test)
    s1 = dict(id=r['id'], arm='scout', seed=SEED, texts=row['texts'], kind=row['kind'], look_rows=row['look_rows'], seconds=t1)
    top = lambda limit, most: names([x['text'] for x in B.merge(tree, kit.tok, limit=B.cut(limit, ends[most]), most=most)])
    L = dict(S16=names(said) if row['kind'] == 'closed' else {}, R16=top(16, 16), T16=top(48, 16), T32=top(48, 32), X16=top(112, 16)); U = {k: t for g in L.values() for k, t in g.items()}; say = list(U.values()); at = {k: i for i, k in enumerate(U)}; ask, marks = B.Ask(net, kit.tok, item['question']), {}
    a2 = dict(id=r['id'], model=kit.name, say=say, size=[len(ask.enc(t)) for t in say], one=ask.checks(('conditions', 'dialog'), say) if say else {}, lists={})
    for name, group in L.items():
        if len(group) < 2: continue
        ix = tuple(at[k] for k in group)
        if ix not in marks: part = [say[i] for i in ix]; marks[ix] = dict(at=list(ix), odds=ask.side(part, 16), even=ask.checks(('conditions~', 'dialog~'), part))
        a2['lists'][name] = marks[ix]
    a2['seconds'] = [t1, t2, lap()]
    return dict(a1=a1, s1=s1, n1=dict(id=r['id'], model=kit.name, seed=SEED, **new), a2=a2)  # a2 is written last: it says that the question is done

def main(kit, name):
    rows = [r for r in map(json.loads, open('questions_dev.jsonl')) if r['half'] == 'A']; rows = sorted(rows, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[slice(*PART)]
    path = {k: Path(f'out/{k}_{name}.jsonl') for k in ('a1', 's1', 'n1', 'a2')}; done = {json.loads(l)['id'] for l in open(path['a2'])} if path['a2'].exists() else set(); start = time.time()
    for k, r in enumerate(rows):
        if r['id'] in done: continue
        if Path('over').exists(): return
        for key, v in one(kit, r).items():
            with open(path[key], 'a') as f: f.write(json.dumps(v, ensure_ascii=False) + '\n')
        if k % 10 == 0: print(name, 'c1', PART, k, '/', len(rows), round(time.time() - start), 's', flush=True)

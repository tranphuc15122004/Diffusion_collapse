"""A small world with a known answer to every question, to rehearse the arms of scout_run without a real model.
usage: python thu_may_gia.py llada|dream folder_of_the_unpacked_package      feeds b200_work with cells and checks what comes back"""
import json, math, os, re, sys, types
from types import SimpleNamespace as NS
name, folder = sys.argv[1:3]
os.chdir(folder); sys.path.insert(0, os.getcwd()); sys.dont_write_bytecode = True
import torch
torch.set_num_threads(1)
torch.cuda.synchronize = lambda: None
torch.cuda.get_device_name = lambda: 'cpu'
torch.cuda.memory_allocated = lambda: 0
V, MASK, STOPS = 6000, 5994, (5992, 5993)


class Tok:
    chat_template, eos_token_id, pad_token_id, mask_token_id = 'x', STOPS[0], STOPS[0], MASK

    def __init__(self):
        self.ids, self.words = {}, {}

    def one(self, w):
        if w not in self.ids:
            self.ids[w] = len(self.ids)
            self.words[self.ids[w]] = w
            assert len(self.ids) < 5900
        return self.ids[w]

    def enc(self, s):
        return [self.one(w) for w in re.findall(r'\s*[A-Za-z0-9]+|\s*[^A-Za-z0-9\s]|\s+', s)]

    def __call__(self, x, **kw):
        if isinstance(x, str):
            return {'input_ids': self.enc(x)}
        rows = [self.enc(s) for s in x]
        assert len({len(r) for r in rows}) == 1
        y = torch.tensor(rows)
        return dict(input_ids=y, attention_mask=torch.ones_like(y))

    def apply_chat_template(self, turns, **kw):
        return ''.join(f"\n<{t['role']}>\n{t['content']}" for t in turns) + '\n<assistant>\n'

    def decode(self, ids, *a, **kw):
        return ''.join(self.words.get(int(t), '') for t in (ids.tolist() if hasattr(ids, 'tolist') else ids))

    def batch_decode(self, rows, **kw):
        return [self.decode(r) for r in rows]


tok = Tok()
GOLD = ['iron', 'copper', 'gold', 'silver', 'tin', 'lead']
GULF = ['Mexico', 'Aden', 'Oman', 'Tonkin']


def chain(kind, said):
    """words that may follow what has been said -> probability; None ends the text"""
    n = len(said)
    metal = {w: p for w, p in zip(GOLD, (.4, .25, .15, .1, .06, .04))}
    if kind == 'first':
        return metal if n == 0 else {None: 1.}
    if kind == 'sentence':
        return {'One': .995, 'An': .005} if n == 0 else {' example': 1.} if n == 1 else {' is': 1.} if n == 2 else {' ' + w: p for w, p in metal.items()} if n == 3 else {None: 1.}
    if kind == 'gulf':
        if n == 0: return {'The': .85, 'Gulf': .15}
        if said[-1] == 'The': return {' Gulf': 1.}
        if said[-1].strip() == 'Gulf': return {' of': 1.}
        if said[-1] == ' of': return {' ' + w: p for w, p in zip(GULF, (.6, .2, .12, .08))}
        return {None: 1.}
    if kind == 'open':
        if n == 0: return {'Sure': 1.}
        if n == 1: return {' ' + w: p for w, p in zip(('red', 'blue', 'green', 'round', 'tall', 'old', 'new', 'soft', 'loud'), (.3, .2, .15, .1, .08, .07, .05, .03, .02))}
        return {' and' if n % 2 else f' word{(n * 7 + len(said[1])) % 40}': 1.} if n < 60 else {None: 1.}
    raise ValueError(kind)


class World(torch.nn.Module):
    device = torch.device('cpu')
    config = NS(mask_token_id=MASK, vocab_size=V)

    def __init__(self):
        super().__init__()
        self.foo = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.kind, self.right, self.start = 'first', set(), None

    def forward(self, input_ids=None, *a, **kw):
        x = input_ids
        z = torch.full((*x.shape, V), -30.)
        for b, row in enumerate(x.tolist()):
            text = tok.decode([t for t in row if t != MASK])
            if 'Answer Yes or No.' in text or 'write its number and Yes' in text:
                self.judge(z[b], row, text)
                continue
            n = next(i for i in range(len(row)) if tok.decode(row[:i]).endswith('<assistant>\n'))
            said = []
            for i in range(n, len(row)):
                law = {None: 1.} if None in said else chain(self.kind, said)
                for w, p in law.items():
                    z[b, i, STOPS[0] if w is None else tok.one(w)] = math.log(p)
                t = row[i]
                best = max(law, key=law.get)
                said.append(best if t == MASK else None if t in STOPS else tok.words[t])
        z = z.roll(-1, 1) if name == 'dream' else z
        return NS(logits=z)

    def judge(self, z, row, text):
        ok = lambda a: any(g.lower() in a.lower() for g in self.right)
        if 'Proposed answers:' in text:
            lines = dict(re.findall(r'\n(\d+)\. ([^\n]*)', text.split('Proposed answers:')[1].split('For each')[0]))
            tail = text.rfind('<assistant>\n')
            at = [i for i, t in enumerate(row) if t == MASK]
            verdicts = [ok(lines[str(k + 1)]) for k in range(len(at))]
        else:
            said = re.findall(r'Proposed answer: ([^\n]*)\n', text) or re.findall(r'<assistant>\n([^\n]*)\n', text)
            at, verdicts = [i for i, t in enumerate(row) if t == MASK], [ok(said[-1])]
        for i, v in zip(at, verdicts):
            for w in ('Yes', ' Yes', 'yes', ' yes'):
                z[i, tok.one(w)] = 3. if v else -3.
            for w in ('No', ' No', 'no', ' no'):
                z[i, tok.one(w)] = -3. if v else 3.


world = World()
from src import llada_sampler as ll, rcd_sampler as rcd
from experiments.reach_dev.pool.lfcode import b200_arms as core, opening, run_first, run_night, run_open, run_open_dream as dr
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.scout_run import b200_work, moving, order


def setup(which, path):
    if which == 'dream':
        dr.MASK, dr.STOPS, dr.EOS = MASK, STOPS, STOPS[0]
        start, run.main = run.main, lambda *a, **k: None
        dr.main([])
        run.main, core.Look.wrap = start, dr.Shifted
    else:
        run_open.setup()
        plain = ll.generate_llada_batch
        ll.generate_llada_batch = lambda *a, **kw: plain(*a, **dict(kw, mask_token_id=MASK, stop_token_ids=STOPS))
    for m in (run, opening):
        m.MASK, m.STOPS = MASK, STOPS
    run.SIZE.update(dev50=(64, 32), covtest=(64, 32), inftest=(128, 64))
    seen = {}
    world.register_forward_pre_hook(lambda m, a, kw: seen.__setitem__('x', a[0] if a else kw['input_ids']), with_kwargs=True)
    return NS(name=which, model=world, tok=tok, seen=seen, proto=__import__('src.data_utils', fromlist=['x']).load_protocol('configs/r6_protocol.yaml'), mode='chat_template', table=rcd.build_binary_role_table(V, list(STOPS), MASK))


core.setup = setup
SCENES = {}  # id -> (kind, accepted answers)


def staged(load):
    def f(data):
        out = []
        for k, r in enumerate(load(data)):
            kind = {'inftest': 'open', 'covsentence': 'sentence', 'shared_prefix': 'gulf', 'popqa': 'gulf'}.get(data) or ('first', 'gulf')[k % 2]
            answers = [[w] for w in (GULF if kind == 'gulf' else GOLD)]
            if kind == 'gulf':
                answers = [[f'The Gulf of {w}', f'Gulf of {w}'] for w in GULF] if data != 'popqa' else [['The Gulf of Aden', 'Gulf of Aden']]
            SCENES[data, r['id']] = kind, answers
            out.append(dict(r, answers=answers) if 'answers' in r else r)
        return out
    return f


plain_questions = order.questions


def paired(level):
    out = {}
    for i, r in plain_questions(level).items():
        early = int(r['word']) == 1
        answers = [[w] for w in GOLD] if early else [[f'The Gulf of {w}'] for w in GULF]
        SCENES['E', i] = ('first' if early else 'gulf'), answers
        out[i] = dict(r, answers=answers, L='1' if early else '4', D='1' if early else '4', j_L='4', j_D='4')
    return out


order.questions = paired


class Lines:
    """stdin: sets the scene before every cell"""
    def __init__(self, cells):
        self.cells = cells

    def __iter__(self):
        for c in self.cells:
            level = 'covtest' if c[0] == 'T' else c[0]
            if c[0] != 'E':
                run_night.load(level) if (level, c[3]) not in SCENES else None
            else:
                order.questions('E')
            world.kind, answers = SCENES[level, c[3]]
            world.right = {w for g in answers for w in g}
            yield json.dumps([c])


if __name__ == '__main__':
    install, first = moving.install, True

    def late():
        install()
        run_night.load = staged(run_night.load)
    moving.install = late
    pick = lambda level, k=2: order.ids(level)[:k]
    cells = [[d, a, s, i] for d, arms, seeds in (('covtest', 'scout openfirst hidden', (404,)), ('covtest', 'scout', (505,)), ('covsentence', 'scout openfirst det_post egi_paper egi_check', (505,)),
             ('shared_prefix', 'scout', (909,)), ('popqa', 'scout', (909,)), ('inftest', 'scout', (404,)), ('T', 'timing_grid', (1201,))) for s in seeds for i in pick(d) for a in arms.split()]
    p = [q for q in order.pairs().values()][:1]
    cells += [['E', a, 1201, r['id']] for q in p for r, arms in zip(q, (order.EARLY, order.LATE)) for a in arms]
    r, w = os.pipe()
    keep = os.dup(1); os.dup2(w, 1); os.close(w)
    import threading
    got = []
    reader = threading.Thread(target=lambda: got.extend(json.loads(l) for l in os.fdopen(r) if l.startswith('{')), daemon=True)
    reader.start()
    sys.stdin = Lines(cells)
    b200_work.main(name, 'none')
    sys.stdout.flush(); os.dup2(keep, 1); os.close(keep)
    reader.join(20)
    rows, bad = {}, []
    for g in got[1:]:
        if 'error' in g:
            bad.append(g['cell'][:3]); print('FAILED', g['cell'], g['error'].strip().splitlines()[-1][:300])
        else:
            rows[tuple(g['cell'])] = g['row']; json.dumps(g['row'], allow_nan=False)
    print(f'{name}: {len(rows)}/{len(cells)} cells ran')
    for (d, a, s, i), y in rows.items():
        kind = SCENES['covtest' if d == 'T' else d, i][0]
        if a == 'scout':
            print(f"  {d:13} {kind:8} place {y['place']} same {bool(y.get('same'))} sequences {y.get('sequences')} cost {y['cost']['sequences']} kinds {[x['kind'] for x in y['path']]} | {y['texts'][:3]}")
    import tempfile; out = os.path.join(tempfile.mkdtemp(), f'rows_{name}.json'); json.dump({'|'.join(map(str, k)): v for k, v in rows.items()}, open(out, 'w')); print('rows:', out)
    sys.exit(bool(bad))

"""Which stop token stands nearest to the first position while it is still open, and does placing THAT token by hand give the same loss of options? LLaDA writes two, <|eot_id|> and <|endoftext|>, Dream only <|endoftext|>.
Real decoding: only states with no content token written yet. By hand: arm `hand` (<|endoftext|> from d on), arm `turn` (<|eot_id|> at d, <|endoftext|> after it). Always the same 50 development questions; description, made after the results were seen.
step 1, where the raw cells are (numpy not needed):  python stop_kind.py extract night_log > rows.json
step 2:  python -m experiments.reach_dev.pool.lfcode.stop_kind rows.json night_cells.jsonl.gz [out.json]"""
import collections, glob, json, math, sys

EOT, EOS = 126348, 126081
NAME = {126348: "eot", 126081: "eos", 151643: "eos", 151645: "eot"}  # LLaDA, Dream


def extract(folder):
    """one row per model, order, question, distance and token: mean log share of the empty canvas, number of states; and the state in which each first token was written"""
    Q, last = collections.defaultdict(list), []
    for f in sorted(glob.glob(f'{folder}/*log_*.json')):
        r = json.load(open(f))
        if not r['arm'].startswith('log_'): continue
        for k in range(8):
            seen = None
            for step in r['first']:
                open_, options, _, d, content = step[k][:5]
                if not open_: break
                seen = (d, r['ids'][k][d] if d < 64 else 0, content, math.log(options / r['first'][0][k][1]))
                if content == 0: Q[r.get('model', 'llada'), r['arm'][4:], r['id'], d, seen[1]].append(seen[3])
            last.append((r.get('model', 'llada'), r['arm'][4:], r['id'], *seen, r['order'][k][0]))
    json.dump(dict(states=[(*k, sum(v) / len(v), len(v)) for k, v in Q.items()], written=last), sys.stdout)


def fewshot():
    """the same rows from the older log with the few-shot prompt (headstrat/headlog), LLaDA"""
    import numpy as np
    from experiments.reach_dev.pool.lfcode.nearest_stop import eff, STOPS
    Q, last = collections.defaultdict(list), []
    for f in sorted(glob.glob('experiments/reach_dev/headstrat/headlog/*.npz')):
        z, r = np.load(f), json.load(open(f[:-3] + 'json')); m, ids, raw = z['masked'], z['ids'], z['raw']
        if r['arm'] not in ('det', 'lfstart2', 'tlc10'): continue
        for k in range(8):
            order, x = np.array(r['order'][k]), np.array(r['ids'][k]); stop = np.isin(x, STOPS); law = lambda s: eff(np.where(np.isin(ids[s, k], STOPS), 0, raw[s, k]).astype(float)); full, seen = law(0), None
            for s in range(m.shape[0]):
                if not m[s, k]: break
                there = order < s + 1; near = np.where(there & stop)[0]; d = int(near.min()) if len(near) else 64; content = int((there & ~stop)[1:].sum()); seen = (d, int(x[d]) if d < 64 else 0, content, float(np.log(law(s) / full)))
                if content == 0: Q['llada', r['arm'], r['id'], d, seen[1]].append(seen[3])
            last.append(('llada', r['arm'], r['id'], *seen, int(order[0])))
    return dict(states=[(*k, sum(v) / len(v), len(v)) for k, v in Q.items()], written=last)


def main(rows, cells, out=None):
    import numpy as np
    from experiments.reach_dev.pool.lfcode.night_tables import lines
    R, T, chat = [r for r in lines(cells) if r['arm'] in ('hand', 'turn', 'gold')], {}, json.load(open(rows))
    for model, mode, D in (('llada', 'unified_fewshot', fewshot()), ('llada', 'chat_template', chat), ('dream', 'chat_template', chat)):
        mine = [r for r in R if r['model'] == model and r['prompt_mode'] == mode]; W = [w for w in D['written'] if w[0] == model]; S = [s for s in D['states'] if s[0] == model]; Z = T[f'{model}|{mode}'] = {'written': {}, 'states': {}}
        hand = {(dict(hand='eos', turn='eot')[r['arm']], r['id'], c): math.log(v[0] / r['first']['none0'][0]) for r in mine if r['arm'] != 'gold' for c, v in r['first'].items() if c.startswith('all')}
        # different right first tokens expected in 8 independent drafts on this canvas, sampler's law; same number on the empty canvas
        right = {(dict(gold='eos', turn='eot')[r['arm']], r['id'], c): v[dict(gold=1, turn=3)[r['arm']]] for r in mine if r['arm'] != 'hand' for c, v in r['first'].items() if c != 'openings'}
        placed = sorted({int(c[3:]) for _, _, c in hand}); close = lambda d: min(placed, key=lambda x: abs(math.log(x / d)))
        print(f'\n== {model}, {mode}: the state in which the first token is written')
        for a in sorted({w[1] for w in W}):
            w = [x for x in W if x[1] == a]; v = Z['written'][a] = dict(drafts=len(w), eot=float(np.mean([NAME.get(x[4]) == 'eot' for x in w])), eos=float(np.mean([NAME.get(x[4]) == 'eos' for x in w])), none=float(np.mean([x[3] == 64 for x in w])), median=float(np.median([x[3] for x in w])), bare=float(np.mean([x[5] == 0 for x in w])), step=float(np.mean([x[7] for x in w])), final=float(np.mean([x[7] == 32 for x in w])))
            for name, some in (('options', False), ('options_with_content', True)):  # share of the empty canvas, mean over questions
                q = collections.defaultdict(list); [q[x[2]].append(x[6]) for x in w if (x[5] > 0) == some]
                if len(q) >= 5: u = np.array([np.mean(x) for x in q.values()]); I = np.random.default_rng(0).integers(0, len(u), (20000, len(u))); v[name] = [float(np.exp(u.mean())), *map(float, np.exp(np.percentile(u[I].mean(1), [2.5, 97.5]))), len(u)]
            q = collections.defaultdict(list)
            for x in w:
                key = (NAME.get(x[4]), x[2], f'all{close(x[3])}')
                if x[5] == 0 and key in right: q[x[2]].append(right[key])
            if len(q) >= 20:
                u, e = np.array([np.mean(x) for x in q.values()]), np.array([right['eos', i, 'none0'] for i in q]); I = np.random.default_rng(0).integers(0, len(u), (20000, len(u))); v['right'] = [float(u.mean()), float(e.mean()), float(u.mean() / e.mean()), *map(float, np.percentile(u[I].mean(1) / e[I].mean(1), [2.5, 97.5])), len(u)]
            print(a, {k: [round(y, 2) for y in x] if isinstance(x, list) else round(x, 2) for k, x in v.items()})
        print('nearest stop | token | share of states | questions | options left, real decoding | by hand, same token, same questions | real / by hand')
        total = collections.Counter()
        for s in S: total[s[3]] += s[6]
        for d in placed:
            for name in ('eot', 'eos', 'any'):  # any: both tokens, the hand-placed value mixed in the same proportion
                q, n = collections.defaultdict(list), 0
                for s in S:
                    t = NAME.get(s[4])
                    if s[3] == d and name in (t, 'any') and (t, s[2], f'all{d}') in hand: q[s[2]].append((s[5], s[6], hand[t, s[2], f'all{d}'])); n += s[6]
                if len(q) < 10: continue
                a, b = (np.array([sum(x[j] * x[1] for x in v) / sum(x[1] for x in v) for v in q.values()]) for j in (0, 2)); I = np.random.default_rng(0).integers(0, len(a), (20000, len(a)))
                f = lambda v: [float(np.exp(v.mean())), *map(float, np.exp(np.percentile(v[I].mean(1), [2.5, 97.5])))]
                Z['states'][f'{name}{d}'] = z = dict(share=n / total[d], questions=len(a), real=f(a), hand=f(b), ratio=f(a - b)); show = lambda v: f'{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]'
                if name != 'any': print(f"{d:2d} | {name} | {100 * z['share']:.0f}% | {len(a)} | {show(z['real'])} | {show(z['hand'])} | {show(z['ratio'])}")
    if out: json.dump(T, open(out, 'w'), indent=1)


if __name__ == '__main__':
    extract(sys.argv[2]) if sys.argv[1] == 'extract' else main(*sys.argv[1:4])

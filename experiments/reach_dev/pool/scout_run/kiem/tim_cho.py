"""Can SCOUT tell from its own tentative answers that nothing is left to choose at a token? Stored tables of the first token only, nothing is generated.

Rule: the tentative answers whose first content word is the same hold at least .95 of the weight q, or the nucleus holds a single opening. Then SCOUT writes that word and looks at the next token.
Where the rule is silent, SCOUT is the locked version, draft for draft.
usage (root of the repository): PYTHONPATH=. python -W ignore experiments/reach_dev/pool/scout_run/kiem/tim_cho.py"""
import collections, gzip, json
import numpy as np
from src.metrics.knowledge import clean_qa_prediction, normalize_text

P = 'experiments/reach_dev/'
FILES = (P + 'pool/lfcode/night/b200/gop/cells_slim.jsonl.gz', P + 'colab_runs/vi_tri_20261227/ket_qua_vi_tri/cells_slim.jsonl.gz')
plain = lambda t: (normalize_text(t).split() or [''])[0]
content = lambda t: next((w for w in normalize_text(clean_qa_prediction(t)).split() if w not in ('a', 'an', 'the')), '')
rows, part = {}, {}
for f in FILES:
    for r in map(json.loads, gzip.open(f, 'rt')):
        if r['arm'] == 'openfirst' and r['model'] in ('llada', 'dream') and r['prompt_mode'] == 'chat_template':
            rows.setdefault((r['data'], r['model']), {}).setdefault(r['id'], r)
        if r.get('parting'):
            part[r['model'], r['id']] = min((-n, int(k)) for k, n in r['parting'].items())[1]


def settled(texts, w, word, need=.95):
    m = collections.Counter()
    for t, x in zip(texts, w): m[word(t)] += x
    return max(m.values()) >= need


def moves(r, word):
    return r['kind'] == 'decided' or r['kind'] == 'closed' and settled(r['options']['said'], r['options']['w'], word)


if __name__ == '__main__':
    for name, word in (('first word as written', plain), ('first content word (scorer clean-up, no article)', content)):
        print('\n' + name)
        for (d, m), rr in sorted(rows.items()):
            hit = [i for i, r in rr.items() if moves(r, word)]; text = f'  {d:14} {m:6} moves on past token 1: {len(hit):3} of {len(rr)}'
            if d == 'shared_prefix':
                late = [i for i in rr if part[m, i] > 1]; text += f' | answers part later: {sum(i in hit for i in late)} of {len(late)} | part at token 1: {sum(i in hit for i in rr if i not in late)} of {len(rr) - len(late)}'
                miss = [i for i in late if i not in hit]
                if miss and word is content: text += ' | missed: ' + '; '.join(', '.join(f'{t.strip()[:22]} {w:.2f}' for t, w in sorted(zip(rr[i]['options']['said'], rr[i]['options']['w']), key=lambda x: -x[1])[:3]) for i in miss)
            print(text)
    # what the rule costs on development questions if the whole weight of the settled word went to its likeliest answer (the worst case: no choice is found further on)
    from experiments.reach_dev.pool.openfirst import dev_table as D
    law = D.law(.25, 2.5, D.THREE)
    print('\ndevelopment questions, expected Acc / #Ans / Recall@8 of eight drafts, worst case for the rule')
    for name, word in (('locked', None), ('first word as written', plain), ('first content word', content)):
        out = []
        for k in D.KEYS:
            v, n = [], 0
            for r in D.ROWS[k]:
                w = law(r); g = r['right']
                if word and settled(r['text'], w, word):
                    n += 1; keep = np.zeros(len(w)); keep[int(np.argmax(w))] = 1; w = keep
                z = np.bincount(g[g >= 0], w[g >= 0]) if (g >= 0).any() else np.zeros(1); u = (1 - (1 - np.minimum(z, 1)) ** 8).sum(); v.append((100 * z.sum(), u, 100 * u / r['n']))
            out.append('%s/%s %.1f/%.2f/%.1f (%d moved)' % (*k, *np.mean(v, 0), n))
        print(f'  {name:24}', ' | '.join(out))

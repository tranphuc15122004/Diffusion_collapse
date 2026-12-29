"""the word cut of moving.settled with a real BPE tokenizer, on every stored table of Dream (Qwen family). Reads tokenizer.json of the Qwen family on this machine"""
import collections, gzip, json, sys
sys.path.insert(0, 'experiments/reach_dev/pool/scout_run/kiem')
import tim_cho as T
from tokenizers import Tokenizer
from experiments.reach_dev.pool.scout_run import moving
import torch
tk = Tokenizer.from_file(sys.argv[1])
class Tok:
    decode = staticmethod(lambda ids: tk.decode(ids, skip_special_tokens=False))
class Fake:
    pass
files = [T.FILES[0], 'experiments/reach_dev/pool/confirm/ket_qua_b200_2026-12-28/cells_slim.jsonl.gz']
seen, first_ok, same, words, cut_bad = set(), collections.Counter(), collections.Counter(), collections.Counter(), []
for f in files:
    for r in map(json.loads, gzip.open(f, 'rt')):
        if r['arm'] != 'openfirst' or r['model'] != 'dream' or r.get('kind') != 'closed' or 'options' not in r or r['data'] in ('newq2rest', 'newopen'):
            continue
        k = (r['data'], r['id'])
        if k in seen: continue
        seen.add(k); o = r['options']
        t = Fake(); t.tok = Tok; t.answers = [tk.encode(s, add_special_tokens=False).ids for s in o['said']]; t.w = torch.tensor(o['w'], dtype=torch.float64)
        for a, v in zip(t.answers, o['tokens']): first_ok[a[0] == v if a else None] += 1
        s = moving.settled(t); old = T.moves(r, T.content)
        same[(s is not None) == bool(old)] += 1
        if s:
            word, share, ids = s; now = Tok.decode(ids); full = next(a for a in t.answers if a[:len(ids)] == ids)
            rest = Tok.decode(full[:len(ids) + 1])[len(now):]
            if moving.content(now) != word or rest[:1].isalnum(): cut_bad.append((k, now, word, rest))
            words[now.strip().split()[-1] if now.strip() else ''] += 1
print('tables', len(seen), '| first token of the re-encoded answer equals the stored one', dict(first_ok))
print('same decision as tim_cho on the text', dict(same), '| words cut wrong', cut_bad[:5], len(cut_bad))
print('tables that move', sum(words.values()), '| last words written', words.most_common(40))

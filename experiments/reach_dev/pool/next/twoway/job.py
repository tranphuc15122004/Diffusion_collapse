"""One question: what the two directions add to the stored left-to-right tree of gop3. Prompts only, no reference answer is on the machine that runs this.
left: the answers of the stored list X16 (tree of 112 rows, sixteen likeliest) as tokens. They are not found again; only the way back is new for them."""
import time
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, method as M
from experiments.reach_dev.pool.next.twoway import core as T
from experiments.reach_dev.pool.qampari.plan import ASK
ROWS, MOST = 112, 16  # as X16: rows read in all behind the test of SCOUT, answers in the list


@torch.inference_mode()
def one(kit, r, left, again=False):
    """again: the stored tree and its marks are made once more, to see that this machine gives the same"""
    item = dict(id=r['id'], split='dev', dataset='coverageqa', question=f"{r['question']} {ASK}"); clean = lambda t: t.strip().rstrip('.') or '-'; clock = [time.time()]
    def lap(): clock.append(time.time()); return round(clock[-1] - clock[-2], 3)
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; net = B.Net(kit.model); short, root, known, test, _ = M.begin(kit, item['question'], prompt, run.SIZE['dev50'][0])
    if not short: return dict(short=False)  # long answers: the locked SCOUT answers, as before
    grow = B.grow if again else T.grow; found = grow(net, prompt, root, ROWS, known, kit.tok, (MOST,)); listed = B.merge(found[0], kit.tok, most=MOST); out = dict(short=True, test=test, rows=net.rows, rounds=found[2], note=found[3] if len(found) > 3 else None); seconds = [lap()]
    out['tree'] = [dict(f, text=clean(kit.tok.decode(f['ids'])), logp=round(f['logp'], 4)) for f in found[0]]; out['list'] = [dict(text=clean(a['text']), p=a['p'], at=list(a['at'])) for a in listed]; lap()
    if len(listed) > 1:
        ask, say = B.Ask(net, kit.tok, item['question']), [a['text'] for a in out['list']]; out.update(even=ask.checks(('conditions~',), say), odds=ask.side(say, 4)); seconds.append(lap())
    if again: return dict(out, seconds=seconds)
    each = {B.key(clean(kit.tok.decode(a))): list(a) for a in [*left, *(a['ids'] for a in reversed(listed))]}; keys = list(each)  # one spelling for each answer of the two lists
    out['back'] = dict(zip([*keys, ''], T.back(net, prompt, T.words(kit.tok, prompt, r['question']), [each[k] for k in keys]))); seconds.append(lap()); return dict(out, seconds=seconds, all_rows=test + net.rows, calls=net.calls)

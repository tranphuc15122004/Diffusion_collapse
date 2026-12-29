"""Additions to the arms of lfcode/b200_arms.py for PREREG_CONFIRM.md: five baselines with the top-p cut that Det, EGI and OpenFirst use, confidence order with another request, and six arms that change the first token or the
first token of the answer. Every other arm is used as it is.

X_topp    the arm X of the main run through the same code path, with the same prompt, seed, noise and settings, plus enforce_top_p=True of src/official_baselines/adapters.py (the partner's switch): before a released program
          draws a token, everything outside the top-p .95 set at temperature .6 is ruled out. The confidence by which a program ranks its positions is not touched. X_topp~t09, X_topp~t12: the same at a sampling temperature of .9 or 1.2, and the cut is made at that temperature.
ask_*     det_post, but the last sentence of the question is replaced by the one of plan.ASK. In ask_list every draft lists five answers and then gives one of them, drawn with a random number of its own; the lists are kept.
hota      the order of `lead`; the broad draw of hot0 ... hot3 is made in the first cell after "One example is". If the usual draw of that cell is a, an or the, it stays, and the next cell gets the broad draw.
          So an article keeps its probability, as a stop token does. A draft that does not begin with these words gets no broad draw.
fork      the first token comes from the model's own law on the empty canvas (temperature 1, top-p .95, at most 16 tokens, no check), every other token from Det. The counterpart of planting a fork before decoding.
blind1    Det, but the first token is drawn in step 1 and shown to the model only in step 32. Its draw is the one of when1 with the same seed.
seen32    first when32, where the first token is written last. Then the draft starts again with this token in step 1, and every other token is written after it by Det. Two decodings, so 512 sequences: a diagnosis, not a method.
listonly  the list of OpenFirst alone: eight independent draws from it, and the draft is the completion that was made for the check. Only to measure its time.
"""
import contextlib, hashlib, re
from unittest.mock import patch
import torch
from src import llada_sampler as llada
from src.official_baselines import adapters
from experiments.reach_dev.pool.lfcode import b200_arms, openfirst, opening, run_first, run_night, run_open
from experiments.reach_dev.pool.m3lf import policy, run
from experiments.reach_dev.pool.position import arms as position
from experiments.reach_dev.pool.position.arms import parting, tables
from experiments.reach_dev.pool.confirm.plan import ASK, COV, CUT, FRAME, NEWO, NEWQ, ONE, PART, POOL, SAY, SENT, TAIL, lines

BLOCK, FEW = 32, 512  # the released programs run here write blocks of 32 cells from left to right; most top-p sets hold fewer than 512 tokens


class Cut:
    """adapters._nucleus_filter_logits for the cells that this step can still write, which are among the first 32 open cells of a draft. The result there is the same (of tokens with equal scores at the edge of the set either may stay, as in any sort); all other cells pass unchanged, and nothing reads their draw.
    Sorting the whole vocabulary for every cell of the canvas, as the function itself does, would cost more than the model."""
    def __init__(self, seen):
        self.seen, self.full, self.calls, self.kept = seen, adapters._nucleus_filter_logits, 0, []

    def __call__(self, logits, temperature, top_p):
        z = logits.float()
        x = self.seen['x'][:, -z.shape[1]:]  # what the model has just read: open cells hold the mask token
        if x.shape != z.shape[:2]:
            raise RuntimeError(f'the cut does not know the cells: {tuple(x.shape)} against {tuple(z.shape[:2])}')
        z = z.clone() if z is logits else z
        cell = x == run.MASK
        cell &= cell.cumsum(1) <= BLOCK
        row = z[cell]
        p, i = (row / temperature).softmax(-1).topk(min(FEW, row.shape[-1]))
        keep = p.cumsum(-1) - p < top_p
        few = p.sum(-1) > top_p + 1e-4  # otherwise the set may be larger than what was looked at
        out = torch.full_like(row, -torch.inf).scatter(-1, i, (row.gather(-1, i) - row.gather(-1, i[:, :1])).masked_fill(~keep, -torch.inf))
        if not few.all():
            out[~few] = self.full(row[~few], temperature, top_p)
        z[cell] = out
        self.calls += 1
        self.kept.append(keep.sum(-1).float().mean().item() if len(keep) else 0.)
        return z


@contextlib.contextmanager
def same_cut(kit):
    cut, plain, used = Cut(kit.seen), adapters.generate_official_baseline_batch, []

    def call(*a, **k):
        out = plain(*a, **dict(k, enforce_top_p=True))
        used.append(out)
        return out
    with patch.object(adapters, 'generate_official_baseline_batch', call), patch.object(adapters, '_nucleus_filter_logits', cut):
        yield cut
    if len(used) != 1 or not cut.calls:
        raise RuntimeError('the cut was never used')


def five(text):
    """the answers of a list: one per line, or separated by commas if everything stands in one line; at most five different ones, without bullets and numbers; a line that ends with a colon announces the list"""
    x = [l for l in re.split(r'[\n;]+', text) if l.strip() and not l.strip().endswith(':')]
    x = re.split(r',\s*', x[0]) if len(x) == 1 else x
    x = [re.sub(r'^\s*(?:[-*•]+\s+|\(?\d{1,2}[.):]+\s*)', '', l).strip() for l in x]
    return list(dict.fromkeys(l for l in x if l and not l.endswith(':')))[:5]


def drawn(kit, item, seed, row):
    from src.data_utils import decode_ids_clipped_at_stop
    from src.metrics.knowledge import match_coverageqa_group
    lists = [five(decode_ids_clipped_at_stop(kit.tok, r, run.STOPS)) for r in row['ids']]
    dice = [int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|{k}|list".encode()).digest()[:8], 'big') for k in range(len(lists))]
    mark = lambda x: match_coverageqa_group(x, item['answers'], item.get('category')) if x else None
    one = [x[d % len(x)] if x else '' for x, d in zip(lists, dice)]
    return dict(row, texts=one, groups=[mark(x) for x in one], lists=lists, list_groups=[[mark(x) for x in l] for l in lists])


# ---------------------------------------------------------------------------------------------------------------- the first token, and the first token of the answer
def written(out, x0):
    """the output of the sampler's draw with other tokens in it; their probabilities come from the same laws"""
    out['x0'] = x0
    for name in ('raw', 'sample', 'rank'):
        out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
    return out


def codes(kit, item, seed):
    return torch.Generator(device=kit.model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big'))  # as in b200_arms.controlled


def write(kit, item, seed, data, sampler, **rank):
    with patch.object(policy, 'lfstart2', lambda: sampler), patch.object(llada, 'generate_llada_batch', lambda *a, plain=llada.generate_llada_batch, **k: plain(*a, **dict(k, **rank))):
        return run_open.plain(kit.model, kit.tok, kit.proto, kit.table, kit.seen, item, seed, 'lfstart2', data, kit.mode)


class Answer(b200_arms.Hot):
    """hota. In the order of `lead` the leftmost open cell is written in every step, so a token that is drawn for it here is the token of the draft"""
    def __init__(self, seen, generator, tok):
        super().__init__(seen, generator, None)
        self.tok, self.open = tok, [True] * opening.K
        words = [tok(s + w, add_special_tokens=False)['input_ids'] for w in ('a', 'an', 'the', 'A', 'An', 'The') for s in ('', ' ')]
        self.small = sorted({w[0] for w in words if len(w) == 1})

    def tokens(self, original):
        ends = {FRAME.lower() + w: w for w in ('', ' a', ' an', ' the')}

        def f(logits, **kw):
            out, self.n = original(logits, **kw), logits.shape[1]
            x0 = out['x0'].clone()
            for k, row in enumerate(self.seen['x'][:, -self.n:].tolist()):
                i = row.index(opening.MASK) if opening.MASK in row else self.n
                if not self.open[k] or i >= min(self.n, self.lead) or set(row[:i]) & set(opening.STOPS):
                    continue
                said = ends.get(' '.join(self.tok.decode(row[:i]).split()).lower())
                if said is None or said == '' and int(x0[k, i]) in self.small:
                    continue
                q, p = out['sample_probs'][k, i].clone(), out['raw_probs'][k, i].clone()
                q[self.small] = p[self.small] = 0.
                if not q.sum() > 0:
                    continue
                v, w, offered = self.law(q, p, row[:i])
                u = torch.rand(1, generator=self.g, device=w.device, dtype=w.dtype) * w.sum()
                j = int(torch.searchsorted(w.cumsum(0), u, right=True).clamp_max(len(v) - 1))
                x0[k, i], self.open[k] = v[j], False
                self.log[k].append((i, int(v[j]), offered, round(float(w[j]), 4)))
            return written(out, x0)
        return f


def hota(kit, item, seed, data):
    s = Answer(kit.seen, codes(kit, item, seed), kit.tok)
    row = write(kit, item, seed, data, s)
    if any(l and x[l[0][0]] != l[0][1] for x, l in zip(row['ids'], s.log)):
        raise RuntimeError('a broad draw was not written')
    return dict(row, opening=s.log)


class Planted(b200_arms.When):
    """the order of Det; the first token is written in step `at`. It is given, or it is what the usual law draws for it in step 1"""
    def __init__(self, seen, generator, at, first=None):
        super().__init__(seen, generator, at)
        self.first = first

    def tokens(self, original):
        draw = super().tokens(original)

        def f(logits, **kw):
            out = draw(logits, **kw)
            x0 = out['x0'].clone()
            if self.first is None:
                self.first = x0[:, 0].tolist()
            x0[:, 0] = x0.new_tensor(self.first)
            return written(out, x0)
        return f


def planted(kit, item, seed, data, at, first=None):
    s = Planted(kit.seen, codes(kit, item, seed), at, first)
    row = write(kit, item, seed, data, s, rank_apply_top_p=True)
    if any(o[0] - min(o) + 1 != at for o in row['order']) or [x[0] for x in row['ids']] != s.first:
        raise RuntimeError('the first token is not the planted one, or it was written in another step')
    return row


def seen32(kit, item, seed, data, late=b200_arms.controlled):
    first = late(kit, item, seed, 'when32', data)
    return dict(planted(kit, item, seed, data, 1, [x[0] for x in first['ids']]), before=first['texts'])


def fork(kit, item, seed, data):
    with patch.dict(run_first.OPENERS, {'opendet': dict(check=False, heat=1.)}):
        return run_first.generate(kit.model, kit.tok, kit.proto, kit.table, kit.seen, item, seed, 'opendet', data, kit.mode)


@torch.inference_mode()
def listonly(kit, item, seed, data):
    from src.data_utils import format_prompt, strip_generation_text
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
    t = openfirst.Table(kit.model, kit.tok, item.get('question') or item['query'], prompt, run.SIZE[data][0])
    if t.kind != 'closed':  # nothing finished to draw from: the whole decoder
        return run_first.generate(kit.model, kit.tok, kit.proto, kit.table, kit.seen, item, seed, 'openfirst', data, kit.mode)
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|list".encode()).digest()[:7], 'big'))
    i = torch.searchsorted(t.w.cpu().cumsum(0), torch.rand(opening.K, generator=g, dtype=torch.float64), right=True).clamp_max(len(t.tokens) - 1).tolist()
    return dict(texts=[strip_generation_text(kit.tok.decode(t.answers[j]), item['dataset']) for j in i], ids=[t.answers[j] for j in i], look_rows=t.rows, kind=t.kind)


OURS = dict(hota=hota, blind1=lambda kit, item, seed, data: planted(kit, item, seed, data, run.SIZE[data][1]), seen32=seen32, fork=fork, listonly=listonly)


def named(text, item):
    """the accepted answer that a full sentence names first, the longer one if two begin at the same word. The words "One example is" are taken off before. Whether a sentence is right is decided by the usual scorer"""
    from src.metrics.knowledge import clean_qa_prediction, match_coverageqa_group, normalize_text
    text = re.sub(rf'^\W*{FRAME}\b', '', text or '', flags=re.I)
    usual = match_coverageqa_group(text, item['answers'], item.get('category')) if text.strip() else None
    if usual is None:
        return None
    said = normalize_text(clean_qa_prediction(text))
    found = [(m.start(), -len(a), g) for g, group in enumerate(item['answers']) for a in map(normalize_text, group) if a and (m := re.search(rf'\b{re.escape(a)}\b', said))]
    return min(found)[2] if found else usual


# ---------------------------------------------------------------------------------------------------------------- the runner
def one_answer():
    """PopQA in the form of CoverageQA: the same last sentence, one accepted answer with its spellings"""
    return [dict(r, question=f"{r['question'].strip()} {TAIL}", answers=[r['possible_answers']], split=r['stratum']) for r in lines('data/frozen/popqa_stratified.jsonl')]


def install():
    """makes the runner of lfcode know the new arms and sets"""
    run.SIZE.update({NEWO: (128, 64), **{d: (64, 32) for d in (NEWQ, ONE, PART, SENT)}})
    whole, load, usual = b200_arms.generate, run_night.load, b200_arms.controlled
    own = {ONE: one_answer, PART: lambda: lines(POOL + 'confirm/parts.jsonl'),
           SENT: lambda: [dict(r, question=r['question'].replace(TAIL, SAY)) for r in load(COV)]}
    run_night.load = lambda data: own[data]() if data in own else load(data)
    run_first.generate = position.generate  # knows egi_check, and passes every other arm on
    b200_arms.HOT.update(dict.fromkeys(OURS))
    b200_arms.controlled = lambda kit, item, seed, arm, data: OURS[arm](kit, item, seed, data) if arm in OURS else usual(kit, item, seed, arm, data)

    def cell(kit, item, seed, arm, data):
        base, _, heat = arm.partition('~')
        if base in CUT:
            with same_cut(kit) as cut:
                row = whole(kit, item, seed, CUT[base] + ('~' + heat if heat else ''), data)
            return dict(row, arm=arm, cut=dict(steps=cut.calls, kept=round(sum(cut.kept) / len(cut.kept), 2)))
        if arm in ASK:
            row = whole(kit, dict(item, question=item['question'].replace(TAIL, '').strip() + ' ' + ASK[arm]), seed, 'det_post', data)
            return dict(drawn(kit, item, seed, row) if arm == 'ask_list' else row, arm=arm)
        with tables():
            row = whole(kit, item, seed, arm, data)
        if data == PART:
            row['parting'] = parting(kit.tok, item['answers'])
        if data == SENT:
            row['groups'] = [named(x, item) for x in row['texts']]
        return row
    b200_arms.generate = cell

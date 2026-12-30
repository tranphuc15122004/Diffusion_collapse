"""The jobs of this package (PREREG.md). They read the question and saved drafts, never an accepted answer.

lead                Prefix as it always ran: every token drawn at temperature .6, top-p .95
prefix_t1           the same program, but every token is drawn at temperature 1, top-p .95. Which cell is written next is still decided from the laws at .6: the ranking of the cells, the stop signals and the content signals.
                    Its eight drafts then get the one Yes/No check of TWIG
prefix_t1_first12   temperature 1 in the first twelve cells only; two development questions
same06              the new code with .6 in place of 1: it has to write what `lead` writes, word for word
check_lead          the check of TWIG on eight drafts of `lead` that an earlier run has written
prefix_t1_checked   prefix_t1, the check, and eight draws in proportion to the odds. On the clock `prefix_t1` itself has no check
twig                the method, unchanged"""
import hashlib, math, time
from unittest.mock import patch
import torch
from src import llada_sampler as llada
from experiments.reach_dev.pool.lfcode import b200_arms as core, opening, run_first
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.next.final import arms as before
from experiments.reach_dev.pool.next.unified import arms as U
BASE, NEAR, DRAWN = run_first.lean.__defaults__[0], 12, ('x0', 'chosen_raw_probs', 'chosen_sample_probs', 'chosen_rank_probs', 'tok_entropy_bits')  # BASE: the sampler's own function, before anything is put around it
USUAL = dict(temperature=.6, top_p=.95, rank_temperature=.6, rank_apply_top_p=False)


def dice(device, state=None):
    where = (torch.cuda, (device,)) if device.type == 'cuda' else (torch, ()); return where[0].get_rng_state(*where[1]) if state is None else where[0].set_rng_state(state, *where[1])


def sampler(heat, near, count):
    """in place of sample_candidates_and_rank_stats: tokens drawn at `heat`, everything that chooses cells as at .6"""
    def two(logits, **kw):
        assert all(kw[k] == v for k, v in USUAL.items()) and len(logits) <= 2, kw; count.append(len(logits))
        if near:  # the same random numbers for both laws, so that this is one draw from a law that depends on the cell
            state = dice(logits.device); hot = BASE(logits, **{**kw, 'temperature': heat}); dice(logits.device, state); out = BASE(logits, **kw); here = torch.arange(logits.shape[1], device=logits.device) < near
            return dict(out, **{k: torch.where(here, hot[k], out[k]) for k in DRAWN})
        out = BASE(logits, **{**kw, 'temperature': heat}); p = out['sample_probs']; assert p.data_ptr() != out['rank_probs'].data_ptr()
        for i in range(len(logits)): p[i:i + 1].copy_(llada.compute_rank_distribution_probs(logits[i:i + 1].float(), temperature=.6, top_p=.95, rank_temperature=.6, rank_apply_top_p=True)[0])
        return out
    return lambda logits, **kw: run_first.lean(logits, full=two, **{**kw, 'rank_chunk_size': 1})


def drafts(kit, item, seed, heat=None, near=0):
    """eight drafts of Prefix; heat None: the untouched program"""
    count, start = [], time.monotonic()
    if heat is None: row = core.generate(kit, item, seed, 'lead', 'covtest')
    else:
        with patch.object(llada, 'sample_candidates_and_rank_stats', sampler(heat, near, count)): row = core.generate(kit, item, seed, 'lead', 'covtest')
        if count != [2] * (4 * run.SIZE['covtest'][1]): raise RuntimeError(f'the new sampler ran {len(count)} times')
    U.sync(kit); stop = [next((i for i, t in enumerate(r) if t in opening.STOPS), None) for r in row['ids']]
    return dict(texts=row['texts'], stop=stop, cost=row['cost'], seconds=round(time.monotonic() - start, 3)), [r[:len(r) if i is None else i + 1] for r, i in zip(row['ids'], stop)]


def check(kit, item, texts):
    """log odds of Yes for every draft, as TWIG asks for them: each different text once, without its final period. None: an empty draft, nothing to check"""
    U.sync(kit); start = time.monotonic(); clean = [(t or '').strip() for t in texts]; ok = [B.key(t) not in ('', '-') for t in clean]; say = list(dict.fromkeys(t.rstrip('.') for t, o in zip(clean, ok) if o)); net = before.reader(kit, item)
    marks = net.check(say) if say else []; assert len(marks) == len(say) and all(map(math.isfinite, marks)); mark = dict(zip(say, marks)); U.sync(kit)
    return dict(marks=[mark[t.rstrip('.')] if o else None for t, o in zip(clean, ok)], check=dict(rows=net.rows, calls=net.calls, seconds=round(time.monotonic() - start, 3)))


def pick(item, seed, marks):
    """eight draws with replacement in proportion to the odds"""
    w = torch.tensor([max(-B.CAP, min(B.CAP, -B.CAP if m is None else m)) for m in marks], dtype=torch.float64).exp(); g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|pick".encode()).digest()[:7], 'big'))
    return torch.multinomial(w, 8, replacement=True, generator=g).tolist()


def digest(x): return hashlib.sha256(repr(x).encode()).hexdigest()[:16]


def job(kit, q, seed, arm, texts=None, timed=False):
    if arm == 'twig': return U.generate(kit, q, 0, 'twig', (seed,))
    item = before.request(kit, q, seed)
    if arm == 'check_lead': return dict(check(kit, item, texts), digest=digest(texts))
    if arm == 'same06':
        (a, x), (b, y), (_, z) = drafts(kit, item, seed), drafts(kit, item, seed, .6), drafts(kit, item, seed); return dict(texts=b['texts'], same=x == y and a['texts'] == b['texts'], again=x == z)
    row, ids = drafts(kit, item, seed, *dict(lead=(None,), prefix_t1=(1.,), prefix_t1_first12=(1., NEAR), prefix_t1_checked=(1.,))[arm]); row['tokens'] = [len(r) for r in ids]
    if arm == 'prefix_t1_checked' or arm == 'prefix_t1' and not timed: row.update(check(kit, item, row['texts']), digest=digest(row['texts']))
    if arm == 'prefix_t1_checked': row['pick'] = pick(item, seed, row['marks']); row['texts'] = [row['texts'][i] for i in row['pick']]
    return row


@torch.inference_mode()
def generate(kit, q, seed, arm, texts=None): return job(kit, q, seed, arm, texts)


@torch.inference_mode()
def clocked(kit, q, seed, arm, first):
    """seconds from the question to the eight texts, the rows that went through the model and the most memory. Each program runs an arm once on `first` before it is measured; that run does not count"""
    warm = kit.__dict__.setdefault('warm', {})
    if arm not in warm: U.sync(kit); start = time.monotonic(); job(kit, first, seed, arm, timed=True); U.sync(kit); warm[arm] = round(time.monotonic() - start, 3)
    cost, gpu = dict(calls=0, rows=0, tokens=0), kit.model.device.type == 'cuda'
    def tally(_, args, kw): x = args[0] if args else kw['input_ids']; cost['calls'] += 1; cost['rows'] += len(x); cost['tokens'] += x.numel()
    hook = kit.model.register_forward_pre_hook(tally, with_kwargs=True)
    try:
        if gpu: torch.cuda.reset_peak_memory_stats()
        U.sync(kit); start = time.monotonic(); row = job(kit, q, seed, arm, timed=True); U.sync(kit); seconds = round(time.monotonic() - start, 3)
    finally: hook.remove()
    texts = row['texts'] if 'texts' in row else row['drafts'][str(seed)]; assert len(texts) == 8
    return dict(seconds=seconds, passed=cost, gigabytes=round(torch.cuda.max_memory_allocated() / 1e9, 2) if gpu else None, first_seconds=warm[arm], check=row.get('check'), cost=row.get('cost'), reads=row.get('reads'))


setup = U.setup

"""run_open on a second model, Dream-v0-Instruct-7B: same rule, constants, prompts, seeds and lengths as on LLaDA. Dream keeps its own schedule, as in the partner's runs.
usage inside the cloud job: main([out, --data ..., --prompt ..., --seeds ..., --arms ...])"""
from unittest.mock import patch
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.lfcode import opening, run_open, run_split, split
from experiments.reach_dev.pool.m3lf import run, run_ref
from experiments.reach_dev.pool.m3plus import verdict

MODEL, REV = 'Dream-org/Dream-v0-Instruct-7B', '05334cb9faaf763692dcf9d8737c642be2b2a6ae'
MASK, STOPS, EOS = 151666, (151643, 151645), 151643


def words(tok):
    """Single-token spellings of Yes and No in this tokenizer."""
    one = lambda s: [t[0] for w in s for t in [tok(w, add_special_tokens=False)['input_ids']] if len(t) == 1]
    y, n = one(('Yes', ' Yes', 'yes')), one(('No', ' No', 'no'))
    assert len(y) == len(n) == 3, (y, n)
    return y, n


class Shifted:
    """Dream's logits at position i - 1 are for token i; the check reads them at i, as the sampler does after its own shift."""
    def __init__(self, model): self.model, self.device = model, model.device

    def __call__(self, x):
        out = self.model(x)
        out.logits = out.logits.roll(1, 1)
        return out


def main(argv, **kw):
    load = ml.load_model_and_tokenizer
    ml.load_model_and_tokenizer = lambda path, proto, *a, **k: load(MODEL, proto, True, precision='bf16', revision=REV)
    for m in (run, opening, split, verdict):
        m.MASK, m.STOPS = MASK, STOPS
    verdict.EOS = EOS
    plain_init, plain_enter = verdict.Verdict.__init__, opening.Opening.__enter__

    def init(self, model, tok, question, seen):
        plain_init(self, Shifted(model), tok, question, seen)
        verdict.YES, verdict.NO = words(tok)

    def enter(self):
        plain_enter(self)  # Dream's loop holds its own reference to the sampler, so it is patched there as well
        self.ctx.enter_context(patch.object(ml, 'sample_candidates_and_rank_stats', llada.sample_candidates_and_rank_stats))
        return self
    verdict.Verdict.__init__, opening.Opening.__enter__ = init, enter

    def generate(model, tok, prompts, **opts):
        out = ml.generate_dream_batch(model, tok, prompts, stop_token_ids=STOPS, **opts)
        return dict(out, nfe=opts['steps'])  # one forward pass per step in this sampler
    llada.generate_llada_batch = generate
    from src.official_baselines import adapters
    official = adapters.generate_official_baseline_batch
    adapters.generate_official_baseline_batch = lambda *a, **k: official(*a, **dict(k, arch='dream'))
    run.SIZE.update(newq2=(64, 32), newopen=(128, 64))
    run_ref.generate, run.ARMS, run.load = run_open.generate, [*run.ARMS, *run_ref.OFFICIAL, *run_split.ARMS, *opening.ARMS], run_open.fresh
    run.generate = run_ref.generate
    run.main(argv, **kw)

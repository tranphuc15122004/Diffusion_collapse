"""run.main on a second model, Dream-v0-Instruct-7B: same rules, constants, prompts, seeds and lengths. Dream keeps its own schedule, as in the partner's runs."""
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.m3lf import run

MODEL, REV = 'Dream-org/Dream-v0-Instruct-7B', '05334cb9faaf763692dcf9d8737c642be2b2a6ae'


def main(argv=None, **kw):
    load = ml.load_model_and_tokenizer
    ml.load_model_and_tokenizer = lambda path, proto, *a, **k: load(MODEL, proto, True, precision='bf16', revision=REV)
    run.MASK, run.STOPS = 151666, (151643, 151645)

    def generate(model, tok, prompts, **opts):
        out = ml.generate_dream_batch(model, tok, prompts, stop_token_ids=run.STOPS, **opts)
        return dict(out, nfe=opts['steps'])  # one forward pass per step in this sampler
    llada.generate_llada_batch = generate
    run.main(argv, **kw)

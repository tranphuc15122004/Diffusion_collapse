"""All remaining stages of PREREG.md in one process per card: the model stays loaded and its memory stays reserved, so no other program can take the card
between stages. Finished cells are skipped. usage: python -u -m experiments.reach_dev.pool.m3lf.run_many part parts"""
import sys, time, traceback
import torch
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.m3lf import run, run_covdev, run_ref

S = '--data newq --prompt chat_template --seeds 1 2 --arms m3_lf tlc_lf'
O = '--data infchat --prompt chat_template --seeds 101 202'
STAGES = [('m3lf', S), ('m3lf', '--data short --prompt chat_template --seeds 101 202 --arms m3 m3_lf lfstart2 tlc_lf'),
          ('m3lf_covdev', '--data newq --prompt chat_template --seeds 101 202 --arms m3 m3_lf lfstart2 tlc_lf'),
          ('m3lf', O + ' --arms m3 m3_lf lfstart2 tlc10 tlc_lf --split val_unseen'),
          ('m3lf_parity', '--data infchat --prompt chat_template --seeds 101 --arms egi_paper tlc_off32 --split dev_touched --limit 2'),
          ('m3lf', O + ' --arms egi_paper tlc_off32 det --split val_unseen'), ('m3lf', O + ' --arms det --split dev_touched')]


def main(part, parts):
    load, kept = ml.load_model_and_tokenizer, []

    def once(*a, **k):
        if not kept:
            kept.append(load(*a, **k))
            hold = torch.empty(int(5.5e9), dtype=torch.uint8, device='cuda'); del hold  # stays reserved by this process
        return kept[0]
    ml.load_model_and_tokenizer = once
    full = llada.sample_candidates_and_rank_stats  # 24 GB card: ranks computed one row at a time, same distributions
    llada.sample_candidates_and_rank_stats = lambda logits, **kw: full(logits, **{**kw, 'rank_chunk_size': 1})
    run.generate, run.ARMS = run_ref.generate, [*run.ARMS, *run_ref.OFFICIAL]
    plain = run.load
    for n, (folder, argv) in enumerate(STAGES, 1):
        run.load = run_covdev.load if folder == 'm3lf_covdev' else plain
        for attempt in range(30):
            try:
                run.main([folder, *argv.split(), '--part', part, parts]); print('STAGE', n, 'OK', time.strftime('%T'), flush=True); break
            except torch.OutOfMemoryError:
                traceback.print_exc(limit=1); print('STAGE', n, 'waiting for memory', attempt, time.strftime('%T'), flush=True); time.sleep(60)
        else:
            raise SystemExit(f'STAGE {n} FAILED')
    print('MANY_DONE', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])

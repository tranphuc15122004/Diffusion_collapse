"""run_lf2.main and the paper's EGI on a 24 GB card: same code, ranks computed one row at a time to save memory (same distributions)."""
import sys
from src import llada_sampler as llada

original = llada.sample_candidates_and_rank_stats
llada.sample_candidates_and_rank_stats = lambda logits, **kw: original(logits, **{**kw, 'rank_chunk_size': 1})
if __name__ == '__main__':
    if sys.argv[1] == 'egi':
        from experiments.reach_dev.headstrat.run_hnr import main
        main([*sys.argv[2:], '--arms', 'egi_paper'])
    else:
        from experiments.reach_dev.pool.lf2plus.run_lf2 import main
        main(sys.argv[1:])

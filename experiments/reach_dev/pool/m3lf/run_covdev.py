"""run.main on the 30 CoverageQA dev questions of the partner's baseline table, same prompt and seeds (a comparison only, not one of the criteria).
usage: as run.py with --data newq; rows carry split dev_touched and covqa ids."""
import json, sys
from pathlib import Path
import torch
from src import llada_sampler as llada
from experiments.reach_dev.pool.m3lf import run


def load(data):
    ids = set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items = [dict(r, split='dev_touched') for r in map(json.loads, filter(str.strip, open('data/frozen/coverageqa.jsonl'))) if r['id'] in ids]
    assert data == 'newq' and len(items) == len(ids) == 30
    return items


if __name__ == '__main__':
    run.load = load
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 30e9:
        full = llada.sample_candidates_and_rank_stats
        llada.sample_candidates_and_rank_stats = lambda logits, **kw: full(logits, **{**kw, 'rank_chunk_size': 1})
    run.main(sys.argv[1:])

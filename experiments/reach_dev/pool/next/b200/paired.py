"""Paired test runs. The first seed measures one complete eight-draft call per decoder."""
import json
import os
import time


def generate(kit, item, data, rule, seeds):
    import torch
    from experiments.reach_dev.pool.next import method, write
    def tick():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()
    def scout(s):
        return write.draft(kit, item, s, data, None)['texts']
    first = seeds[0]
    start = tick()
    ref = {str(first): scout(first)}
    middle = tick()
    table, used = method.table(kit, item, data, rule)
    def draw(s):
        if table is not None:
            return write.straight(kit, item, s, table)['texts']
        return write.draft(kit, item, s, data, None, used)['texts']
    new = {str(first): draw(first)}
    end = tick()
    # No seed amortization in the timing. The remaining seeds share the frozen table.
    for seed in seeds[1:]:
        ref[str(seed)] = scout(seed)
        new[str(seed)] = draw(seed)
    return dict(scout=ref, drafts=new, table=getattr(table, 'note', None), extra_rows=used,
                timing_seed=first, scout_seconds=middle-start, seconds=end-middle)


def embed(out):
    from experiments.reach_dev.pool.lfcode import b200, b200_plan
    os.environ['CUDA_VISIBLE_DEVICES'] = str(b200.cards()[0])
    from experiments.reach_dev.pool.lfcode import b200_report
    from . import pack
    rows = [dict(model=r['model'], data='inftest', id=r['id'], arm=arm, seed=s, texts=texts)
            for r in pack.rows(out / 'cells.jsonl') if r['data'] == 'inftest'
            for arm in ('scout', 'drafts') for s, texts in r[arm].items()]
    if not rows:
        raise RuntimeError('Missing Infinity-Chat generations')
    model = b200.local(*b200_plan.SCORER) or b200.fetch(*b200_plan.SCORER)
    scores = {}
    b200_report.similar(rows, scores, model)
    if len(scores) != len(rows):
        raise ValueError('Incomplete BGE-M3 similarities')
    tmp = out / 'sims.tmp'
    tmp.write_text(json.dumps(scores, allow_nan=False))
    tmp.replace(out / 'sims.json')

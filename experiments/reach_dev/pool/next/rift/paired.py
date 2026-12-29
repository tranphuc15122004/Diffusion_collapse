import os,json

def embed(out):
    from experiments.reach_dev.pool.lfcode import b200, b200_plan
    os.environ['CUDA_VISIBLE_DEVICES'] = str(b200.cards()[0])
    from experiments.reach_dev.pool.lfcode import b200_report
    from . import pack
    rows = [dict(model=r['model'], data='inftest', id=r['id'], arm=arm, seed=s, texts=texts)
            for r in pack.rows(out / 'cells.jsonl') if r['data'] == 'inftest'
            for arm, result in r['results'].items() for s, texts in result['drafts'].items()]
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

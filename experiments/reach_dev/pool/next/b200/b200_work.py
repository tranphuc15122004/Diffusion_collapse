"""One model per process. Reads lists of [set, arm, seed, id], answers with one row for each. usage: python -m experiments.reach_dev.pool.next.b200.b200_work model path"""
import json, os, sys, traceback


def main(name, path):
    out = os.fdopen(os.dup(1), 'w'); os.dup2(2, 1)  # whatever a library prints goes to the log
    import runpy, time, torch
    from src.data_utils import format_prompt
    from experiments.reach_dev.pool.lfcode import b200_arms as core
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.next import branch as B, method as M, write as W
    from experiments.reach_dev.pool.qampari.plan import ASK
    from . import order
    send = lambda **x: print(json.dumps(x, allow_nan=False, ensure_ascii=False), file=out, flush=True)
    kit, sets, rule = core.setup(name, path), {}, order.STAGE.get('rule'); run.SIZE.setdefault('covsentence', (64, 32)); lists = runpy.run_path(str(order.HERE / 'lists.py'))['one'] if order.STAGE['what'] == 'gop' else None

    def one(level, arm, seed, i):
        if level not in sets: sets[level] = order.rows(level)
        r = sets[level][i]
        if arm == 'lists': return lists(kit, r, seed)
        item = dict(id=i, split='dev', dataset='infinity_chat', query=r['query']) if 'query' in r else dict(id=i, split='dev', dataset='coverageqa', question=f"{r['question']} {ASK}" if level in 'AB' else r['question'])
        if arm == 'tree':
            prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
            short, root, known, _, _ = M.begin(kit, r['query'], prompt, run.SIZE['infchat'][0]); tree = B.grow(B.Net(kit.model), prompt, root, 112, known)[0]; return dict(short=short, finished=[[kit.tok.decode(x['ids']), x['used']] for x in tree if x['ended']], long=sum(not x['ended'] for x in tree))
        data = 'dev50' if level in 'AB' else level; start = time.time()
        if arm == 'decode':  # for comparison: the same table, but every draft is decoded behind its last branch point
            t, used = M.table(kit, item, data, M.LIGHT)
            if t is None: return dict(same=True)
            row = W.draft(kit, item, seed, data, t); return dict(texts=row['texts'], pick=row['pick'], table=t.note, seconds=round(time.time() - start, 2))
        from .paired import generate
        return generate(kit, item, data, rule, order.SEEDS[level])
    send(ready=name, device=f'{torch.cuda.get_device_name()} | torch {torch.__version__}', gigabytes=round(torch.cuda.memory_allocated() / 1e9, 1))
    for line in sys.stdin:
        for cell in json.loads(line):
            level, arm, seed, i = cell
            try:
                with torch.inference_mode(): row = one(level, arm, seed, i)
                send(cell=cell, row=dict(row, model=name, data=level, arm=arm, seed=seed, id=i))
            except Exception as e:
                send(cell=cell, error=traceback.format_exc()[-3000:], memory=isinstance(e, torch.OutOfMemoryError)); torch.cuda.empty_cache()


if __name__ == '__main__': main(*sys.argv[1:3])

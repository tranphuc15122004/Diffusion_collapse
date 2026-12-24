"""Night plan of 2026-12-24 for both models. It needs no laptop: two cards take the same list of cells from its two ends, finished cells are skipped, a broken stage is left out.
Arm `budget` is budget.py with budget_weights.json, fitted on opened questions before this run and then fixed; the same file serves both models.
usage: python -u -m experiments.reach_dev.pool.lfcode.run_night plan part      plan: PLANS below, part 0 or 1"""
import contextlib, hashlib, json, os, sys, time, traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.lfcode import run_open
from experiments.reach_dev.pool.lfcode.budget import Budget, Look
from experiments.reach_dev.pool.lfcode.split import Check
from experiments.reach_dev.pool.m3lf import policy, run, run_covdev, run_ref

HERE, F, T, END = Path(__file__).parent, 'unified_fewshot', 'chat_template', os.environ.get('NIGHT_END', '07:05')
NEW = {'budget': {}, 'budget_nolook': dict(nolook=True)}
MAIN = 'budget open lfstart2 m3'
# folder, data, prompt, seeds, arms, split, limit
PLANS = {
    'dream_smoke': [('night_smoke_dream', 'newq2', T, [1], MAIN, None, 1), ('night_smoke_dream', 'infchat', T, [101], 'budget m3', 'dev_touched', 1)],
    'llada_a': [('night_smoke', 'newq2', T, [1], 'budget', None, 2), ('night_dev', 'newq2', T, [1], 'budget', None, 120), ('night_dev', 'newq2', F, [1], 'budget', None, 120), 'GATE',
                ('night_test', 'covtest', T, [404, 505], 'budget open m3', None, 0), ('night_dev', 'infchat', T, [101], 'budget', 'dev_touched', 0)],
    'dream_a': [('night_dev_dream', 'newq2', T, [1], 'budget', None, 120), 'GATE', ('night_test_dream', 'covtest', T, [404, 505], MAIN + ' egi_paper', None, 0)],
    'llada_b': [('night_test', 'inftest', T, [404, 505], 'budget open m3 egi_paper', None, 0)],
    'dream_b': [('night_test_dream', 'inftest', T, [404, 505], 'budget open m3 egi_paper', None, 0), ('night_dev_dream', 'short', T, [101, 202], 'budget m3', None, 0),
                ('night_log_dream', 'dev50', T, [1], 'hand log_det log_lfstart2', None, 0), ('night_log_dream', 'dev50', F, [1], 'hand', None, 0), ('night_dev_dream', 'newq2', T, [1], 'list8', None, 120)],
    'dream_c': [('night_test_dream', 'covtest', T, [404, 505], 'det', None, 0), ('night_log_dream', 'dev50', T, [1], 'gold', None, 0), ('night_log_dream', 'dev50', F, [1], 'gold', None, 0)],  # T2 names Det, the first Dream plan left it out
    'llada_d': [('night_log', 'dev50', T, [1], 'gold', None, 0), ('night_log', 'dev50', F, [1], 'gold', None, 0)],
    # Det as in the partner's Phase C runs, which rank positions after the top-p cut; every other run here ranks them before it, like the partner's PCD and RCD runs. Baseline only, added after the test results were read
    'dream_e': [('night_test_dream', 'covtest', T, [404, 505], 'det_post', None, 0)], 'llada_e': [('night_log', 'dev50', F, [1], 'turn', None, 0), ('night_log', 'dev50', T, [1], 'turn', None, 0), ('night_test', 'covtest', T, [404, 505], 'det_post', None, 0)],
    'llada_c': [('night_dev', 'newq2', T, [1], 'list8', None, 120), ('night_dev', 'short', T, [101, 202], 'budget m3', None, 0), ('night_log', 'dev50', T, [1], 'hand log_det log_lfstart2', None, 0), ('night_log', 'dev50', F, [1], 'hand', None, 0),
                ('night_dev', 'newq2', T, [1], 'budget_nolook', None, 120), ('lfcode_final', 'short', T, [101, 202], 'open lfstart2', None, 0),
                ('night_dev', 'newq2', T, [1], 'open_once open_nocheck open_indep', None, 120), ('m3lf_covdev', 'covdev', T, [101, 202], 'open lfstart2 budget', None, 0)]}
base, base_load = run_open.generate, run_open.fresh


@contextlib.contextmanager
def watch(seen, n, steps):
    """Arms log_*: writes down, before every step, what the first token could still be (effective number of content options and their total chance under the model's own law), the position of the
    leftmost stop token (n: none yet) and the number of content tokens already written. It only reads, so the drafts are those of the plain arm."""
    def spy(full):
        def f(logits, **kw):
            out = full(logits, **kw); x, p = seen['x'][:, -n:], out['raw_probs'][:, 0].double(); stop = torch.isin(x, x.new_tensor(run.STOPS)); p[:, list(run.STOPS)] = 0; mass = p.sum(-1); q = p / mass[:, None].clamp_min(1e-300)
            near = torch.where(stop.any(1), stop.int().argmax(1), n); text = (~stop & (x != run.MASK))[:, 1:].sum(1)
            steps.append([[bool(o), round(float(e), 4), round(float(m), 5), int(a), int(t)] for o, e, m, a, t in zip(x[:, 0] == run.MASK, torch.exp(-torch.special.xlogy(q, q).sum(-1)), mass, near, text)]); return out
        return f
    name = 'sample_candidates_and_rank_stats'
    with patch.object(llada, name, spy(getattr(llada, name))), patch.object(ml, name, spy(getattr(ml, name))):
        yield


HAND = [('none', 0)] + [('all', d) for d in (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48)] + [('one', d) for d in (1, 2, 3, 4, 5, 6, 8, 16)] + [('newline', d) for d in (2, 3, 6)]


@torch.inference_mode()
def by_hand(model, tok, prompt, n):
    """Arm `hand`: no decoding. Stop tokens are placed on an empty canvas (one at d, all from d on, or newlines from d on) and the first token's law is read, as in pool/wall/PREREG_WALL.md."""
    p = torch.tensor(tok(prompt, add_special_tokens=False)['input_ids'], device=model.device); line = tok('\n', add_special_tokens=False)['input_ids'][-1]; C = torch.full((len(HAND), n), run.MASK, device=model.device); out = {}
    for row, (kind, d) in zip(C, HAND):
        if kind == 'one': row[d] = run.STOPS[0]
        elif kind != 'none': row[d:] = line if kind == 'newline' else run.STOPS[0]
    for i in range(0, len(HAND), 8):
        L = Look.wrap(model)(torch.cat([p.expand(len(C[i:i + 8]), -1), C[i:i + 8]], 1)).logits[:, len(p)].double(); L[:, run.MASK] = -torch.inf; q = L.softmax(-1); q[:, list(run.STOPS)] = 0; mass = q.sum(-1); q = q / mass[:, None].clamp_min(1e-300)
        out.update({f'{k}{d}': [round(float(e), 4), round(float(m), 5)] for (k, d), e, m in zip(HAND[i:i + 8], torch.exp(-torch.special.xlogy(q, q).sum(-1)), mass)})
    return out


@torch.inference_mode()
def by_list(model, tok, item):
    """Arm `list8`, the plain alternative to eight drafts: one greedy pass is asked for eight different answers at once (one row, 64 tokens, 64 steps). Request and parsing as in lf2plus/run_wide.py, here for either model."""
    import re
    from experiments.reach_dev.pool.m3plus.verdict import TAIL
    ask = f"{item['question'].replace(TAIL, '').strip().rstrip('.')}. Give 8 different correct answers, one per line, without numbering or explanation."
    p = tok(tok.apply_chat_template([{'role': 'user', 'content': ask}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)['input_ids']; x = torch.tensor(p + [run.MASK] * 64, device=model.device)[None]; net = Look.wrap(model)
    for _ in range(64):
        z = net(x).logits[0].float(); z[:, run.MASK] = -torch.inf; c, best = z.softmax(-1).max(-1); i = c.masked_fill(x[0] != run.MASK, -1).argmax(); x[0, i] = best[i]
    ids = x[0, len(p):].tolist(); text = tok.decode(ids[:next((k for k, t in enumerate(ids) if t in run.STOPS), 64)], skip_special_tokens=True)
    lines = [re.sub(r'^[\s\d.)*-]+', '', t).strip() for t in re.split(r'\n|,|;', text)]; return ([t for t in lines if t] + [''] * 8)[:8], ids


def openings(tok, answers):
    """first tokens that begin a right answer: every alias with and without a leading space, as written, in lower case and capitalised; a token must spell at least two letters of the alias (one, if the alias has only one)"""
    out = set()
    for a in {x for g in answers for x in ([g] if isinstance(g, str) else g) if isinstance(x, str) and x.strip()}:
        for v in {a, a.lower(), a[:1].upper() + a[1:]}:
            for t in (v, ' ' + v):
                i = tok(t, add_special_tokens=False)['input_ids'][0]; w = tok.decode([i]).strip()
                if len(w) >= min(2, len(a.strip())) and a.strip().lower().startswith(w.lower()) and i not in run.STOPS: out.add(i)
    return sorted(out)


@torch.inference_mode()
def by_gold(model, tok, item, prompt, n, heat=.6, nucleus=.95):
    """Arm `gold`: the canvases of `hand`, read through the sampler's own law (temperature .6, top-p .95). For each canvas: share of drafts whose first token begins a right answer; expected number of different right first
    tokens in 8 independent drafts; chance of a stop token in first place; the same share under the plain law."""
    p = torch.tensor(tok(prompt, add_special_tokens=False)['input_ids'], device=model.device); line = tok('\n', add_special_tokens=False)['input_ids'][-1]; C = torch.full((len(HAND), n), run.MASK, device=model.device); G = openings(tok, item['answers']); out = {'openings': len(G)}
    for row, (kind, d) in zip(C, HAND):
        if kind == 'one': row[d] = run.STOPS[0]
        elif kind != 'none': row[d:] = line if kind == 'newline' else run.STOPS[0]
    for i in range(0, len(HAND), 8):
        L = Look.wrap(model)(torch.cat([p.expand(len(C[i:i + 8]), -1), C[i:i + 8]], 1)).logits[:, len(p)].double(); L[:, run.MASK] = -torch.inf; raw = L.softmax(-1); q, o = (L / heat).softmax(-1).sort(-1, descending=True)
        q = torch.where(q.cumsum(-1) - q < nucleus, q, 0.); q = torch.zeros_like(raw).scatter(1, o, q / q.sum(-1, keepdim=True)); g = q[:, G]
        out.update({f'{k}{d}': [round(float(v), 5) for v in (a, u, s, b)] for (k, d), a, u, s, b in zip(HAND[i:i + 8], g.sum(-1), (1 - (1 - g) ** 8).sum(-1), q[:, list(run.STOPS)].sum(-1), raw[:, G].sum(-1))})
    return out


@torch.inference_mode()
def by_turn(model, tok, item, prompt, n, heat=.6, nucleus=.95):
    """Arm `turn` (LLaDA): `hand` and `gold` again with the stop written as real decoding writes it, <|eot_id|> at d and <|endoftext|> after it. `hand` and `gold` put <|endoftext|> at d, so the end of
    the turn still had to fit in front of it. For each canvas: effective number of content options and their total chance under the plain law, then the first three numbers of `gold`."""
    p = torch.tensor(tok(prompt, add_special_tokens=False)['input_ids'], device=model.device); G = openings(tok, item['answers']); H = [h for h in HAND if h[0] != 'newline']; C = torch.full((len(H), n), run.MASK, device=model.device); out = {'openings': len(G)}
    for row, (kind, d) in zip(C, H):
        if kind != 'none': row[d] = run.STOPS[1]
        if kind == 'all': row[d + 1:] = run.STOPS[0]
    for i in range(0, len(H), 8):
        L = Look.wrap(model)(torch.cat([p.expand(len(C[i:i + 8]), -1), C[i:i + 8]], 1)).logits[:, len(p)].double(); L[:, run.MASK] = -torch.inf; own = L.softmax(-1); own[:, list(run.STOPS)] = 0; mass = own.sum(-1); own = own / mass[:, None].clamp_min(1e-300)
        q, o = (L / heat).softmax(-1).sort(-1, descending=True); q = torch.where(q.cumsum(-1) - q < nucleus, q, 0.); q = torch.zeros_like(L).scatter(1, o, q / q.sum(-1, keepdim=True)); g = q[:, G]
        out.update({f'{k}{d}': [round(float(v), 5) for v in w] for (k, d), *w in zip(H[i:i + 8], torch.exp(-torch.special.xlogy(own, own).sum(-1)), mass, g.sum(-1), (1 - (1 - g) ** 8).sum(-1), q[:, list(run.STOPS)].sum(-1))})
    return out


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    from src.data_utils import format_prompt
    from src.metrics.knowledge import match_coverageqa_group
    if arm in ('hand', 'gold', 'turn'):
        start = time.monotonic(); prompt = format_prompt(item, proto, mode=mode, tokenizer=tok); first = by_hand(model, tok, prompt, run.SIZE[data][0]) if arm == 'hand' else dict(gold=by_gold, turn=by_turn)[arm](model, tok, item, prompt, run.SIZE[data][0])
        return dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - start, texts=[], ids=[], groups=[], first=first)
    if arm == 'list8':
        start = time.monotonic(); texts, ids = by_list(model, tok, item)
        row = dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - start, texts=texts, ids=[ids] * 8)
    elif arm.startswith('log_'):
        steps = []
        with watch(seen, run.SIZE[data][0], steps):
            row = dict(base(model, tok, proto, table, seen, item, seed, arm[4:], data, mode), arm=arm, first=steps)
        assert len(steps) == run.SIZE[data][1], len(steps)
    elif arm == 'det_post':
        with patch.object(llada, 'generate_llada_batch', lambda *a, plain=llada.generate_llada_batch, **k: plain(*a, **dict(k, rank_apply_top_p=True))):
            row = dict(base(model, tok, proto, table, seen, item, seed, 'det', data, mode), arm=arm)
    elif arm not in NEW:
        row = base(model, tok, proto, table, seen, item, seed, arm, data, mode)
    else:
        fit = json.loads((HERE / 'budget_weights.json').read_text()); no = NEW[arm].get('nolook', False); question = item.get('question') or item['query']
        g = torch.Generator(device=model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big'))
        judge = Check(model, tok, question, seen)
        look = None if no else Look(model, tok, question, tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids'], seen)
        s = Budget(seen, g, judge, look, gap=fit['gap'], weights=fit['no_look' if no else 'full'])
        with patch.object(policy, 'lfstart2', lambda: s):
            row = run_open.plain(model, tok, proto, table, seen, item, seed, 'lfstart2', data, mode)
        row = dict(row, arm=arm, opening=s.log, mass=s.mass, check_rows=judge.rows, look_rows=look.rows if look else 0,
                   options={' '.join(map(str, k)): {str(t): [round(x, 4) for x in v] for t, v in d.items()} for k, d in s.known.items()})
    if 'answers' in item:
        row.update(gold_count=len(item['answers']), groups=[match_coverageqa_group(x, item['answers'], item.get('category')) if x else None for x in row['texts']])
    return row


def load(data):
    from src.data_utils import load_frozen_dataset
    if data == 'covdev':
        return run_covdev.load('newq')
    if data == 'dev50':  # the questions of headstrat/headlog and pool/wall
        which = {i: k for k in ('dev_touched', 'val_unseen') for i in json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa'][k]}; assert len(which) == 50
        return [dict(r, split=which[r['id']]) for r in load_frozen_dataset('coverageqa', allowed_ids=set(which))]
    if data == 'newq2rest':
        return [dict(r, split='unopened') for r in sorted(base_load('newq2'), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[120:]]
    if data in ('covtest', 'inftest'):
        name = dict(covtest='coverageqa', inftest='infinity_chat100')[data]; ids = set(json.loads(Path('configs/split_manifest.json').read_text())['splits'][name]['test_unseen'])
        R = [dict(r, split='test_unseen') for r in load_frozen_dataset(name, allowed_ids=ids, allow_test_unseen=True)]  # one approved run after the lock: PREREG_BUDGET.md
        assert len(R) == len(ids) == dict(covtest=95, inftest=50)[data]
        return R
    return base_load(data)


def gate(tag):
    """Fixed before the run: `budget` may see the test questions only if on the 120 opened ones it is at most 1 point less accurate than LFstart2, the method it extends, and gives at least .2 more
    distinct right answers per question. The log says passed or failed; the size goes to a file."""
    modes, need = ([T], 120) if tag else ([T, F], 240)
    for _ in range(100):
        cells = [f for m in modes for f in Path('night_dev' + tag).glob(f'newq2_{m}_1_*_budget.json')]
        if len(cells) >= need: break
        time.sleep(15)
    old = {(r['prompt_mode'], r['id']): r for r in map(json.loads, open(HERE / f'gate_lfstart2{tag}.jsonl'))}
    f = lambda r: (100 * np.mean([g is not None for g in r['groups']]), len({g for g in r['groups'] if g is not None}))
    d = np.array([np.subtract(f(r), f(old[r['prompt_mode'], r['id']])) for r in (json.loads(c.read_text()) for c in cells)]).mean(0); ok = bool(len(cells) >= .9 * need and d[0] >= -1 and d[1] >= .2)
    Path(f'night_gate{tag}.json').write_text(json.dumps(dict(cells=len(cells), accuracy=round(d[0], 2), groups=round(d[1], 3), passed=ok))); print('GATE', tag, len(cells), 'passed' if ok else 'FAILED', flush=True)
    return ok


def main(name, part):
    from src.data_utils import load_protocol
    from src.rcd_sampler import build_role_lookup_table
    tag, part = '_dream' if name.startswith('dream') else '', int(part)
    if tag:  # run_open_dream.main sets every constant of the second model and would then start; here it only sets them
        from experiments.reach_dev.pool.lfcode import run_open_dream as dream
        start, run.main = run.main, lambda *a, **k: None
        dream.main([]); run.main = start; Look.wrap = dream.Shifted
    else:
        run_open.setup()
    run.SIZE.update(dev50=(64, 32), newq2rest=(64, 32), covtest=(64, 32), covdev=(64, 32), inftest=(128, 64)); run_ref.generate, run.load = generate, load; run.generate = generate
    for m in (llada, ml):  # 24 GB card: ranks computed one row at a time, same distributions
        m.sample_candidates_and_rank_stats = lambda logits, full=m.sample_candidates_and_rank_stats, **kw: full(logits, **{**kw, 'rank_chunk_size': 1})
    proto = load_protocol('configs/r6_protocol.yaml')
    for wait in range(900):
        try:
            grab = torch.empty(int(20.5e9), dtype=torch.uint8, device='cuda'); del grab  # takes the card in one step before the slow loading; holds nothing while it waits
            model, tok = ml.load_model_and_tokenizer(str(Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct/snapshots' / run.REV), proto, True, precision='bf16', revision=run.REV); break
        except torch.OutOfMemoryError:
            print('waiting for memory', time.strftime('%T'), flush=True) if wait % 15 == 0 else None; torch.cuda.empty_cache(); time.sleep(20)
    assert next(model.parameters()).dtype == torch.bfloat16
    reserve = torch.empty(int(5.5e9), dtype=torch.uint8, device='cuda'); del reserve  # stays reserved by this process
    table = build_role_lookup_table(tok, model.config.vocab_size, list(run.STOPS), mask_token_id=run.MASK, device=model.device); seen, allowed = {}, True
    model.register_forward_pre_hook(lambda m, args, kw: seen.__setitem__('x', args[0] if args else kw['input_ids']), with_kwargs=True)
    device = f'{torch.cuda.get_device_name()}_{torch.__version__}'; print('READY', name, device, time.strftime('%T'), flush=True)
    for stage in PLANS[name]:
        if stage == 'GATE':
            allowed = gate(tag); continue
        folder, data, mode, seeds, arms, split, limit = stage; out = Path(folder); out.mkdir(exist_ok=True)
        items = sorted((r for r in load(data) if split is None or r['split'] == split), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:limit or None]
        cells, bad = [(s, r, a) for s in seeds for r in items for a in arms.split() if allowed or a not in NEW], 0
        for s, r, a in cells[::-1] if part else cells:
            dest = out / f"{'newq' if data == 'covdev' else data}_{mode}_{s}_{r['id']}_{a}.json"
            if dest.exists(): continue
            if '06' < time.strftime('%H') < '12' and time.strftime('%H:%M') >= END:
                print('TIME IS UP', name, folder, data, flush=True); return
            for attempt in range(20):
                try:
                    row = dict(generate(model, tok, proto, table, seen, r, s, a, 'newq' if data == 'covdev' else data, mode), model=tag[1:] or 'llada', backend=device); break
                except torch.OutOfMemoryError:
                    print('waiting for memory', time.strftime('%T'), flush=True); torch.cuda.empty_cache(); time.sleep(30)
                except Exception:
                    traceback.print_exc(); row = None; bad += 1; break
            else:
                row = None; bad += 1
            if row is None:
                print('CELL LEFT OUT', data, s, r['id'], a, flush=True)
                if bad >= 4: print('STAGE LEFT OUT', stage, flush=True); break
                continue
            tmp = dest.with_suffix(f'.tmp{part}'); tmp.write_text(json.dumps(row)); tmp.replace(dest); print(s, r['id'], a, round(row['seconds'], 1), flush=True)  # progress only, no scores
        print('STAGE', name, folder, data, mode, 'OK', time.strftime('%T'), flush=True)
    print('PLAN DONE', name, time.strftime('%T'), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])

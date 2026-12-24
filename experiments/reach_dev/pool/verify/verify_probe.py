"""Label-free verifier signals for stored candidate answers (PREREG_VERIFY.md)."""
import json, os, re, sys, time
from pathlib import Path
import torch
REV, MASK, EOS = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 126336, 126081
TAIL = ' Only provide the answer without explanation or punctuation.'


@torch.inference_mode()
def main(cands, out):
    from src.data_utils import load_protocol, load_frozen_dataset, format_prompt
    from src.model_loader import load_model_and_tokenizer
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    ids = set(split['dev_touched']) | set(split['val_unseen']); assert not ids & set(split['test_unseen'])
    items = {r['id']: r for r in load_frozen_dataset('coverageqa', allowed_ids=ids)}
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
    chat = lambda s: enc(tok.apply_chat_template([{'role': 'user', 'content': s}], tokenize=False, add_generation_prompt=True))
    yes, no = ([t for w in ws for t in enc(w)[:1]] for ws in (('Yes', ' Yes', 'yes'), ('No', ' No', 'no')))
    print('yes', yes, 'no', no, flush=True)
    few = lambda q, end='Answer:': enc(format_prompt(dict(dataset='coverageqa', question=q), proto, mode='unified_fewshot')[:-len('Answer:')] + end)

    def run(seqs, want):
        """log-probabilities at the wanted positions; one sequence per row, grouped by length (no padding)."""
        res, order = [None] * len(seqs), sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        while order:
            n = len(seqs[order[0]]); batch = [i for i in order if len(seqs[i]) == n][:4]
            order = [i for i in order if i not in set(batch)]
            lp = model(torch.tensor([seqs[i] for i in batch], device=model.device)).logits
            for r, i in enumerate(batch):
                res[i] = lp[r, want[i]].float().log_softmax(-1).cpu()
        return res

    rows = json.loads(Path(cands).read_text()); t0 = time.time(); shown = 0
    for qid in sorted({r['q'] for r in rows}):
        R = [r for r in rows if r['q'] == qid]; q = items[qid]['question']; core = q.replace(TAIL, '').strip().rstrip('.')
        rest = re.sub(r'^(Please name|Name|Who is) ', '', core.rstrip('?'))
        views = [f'Give one correct answer. {q}', f'What is an example of {rest}?{TAIL}', f'Can you tell me {rest}?{TAIL}', f'I am looking for {rest}. Please give me one.{TAIL}']
        S, W = [], []
        for v in [q, *views]: p = few(v); S.append(p + [MASK] * 64); W.append([len(p)])
        for e in ('Correct answer:', 'Wrong answer:'): p = few(q, e); S.append(p + [MASK] * 64); W.append([len(p)])
        head = run(S, W)
        ask = 'Question: %s\nProposed answer: %s\nIs the proposed answer correct? Answer Yes or No.'
        S, W = [], []
        for r in R:
            p = chat(ask % (core + '.', r['text'])); S.append(p + [MASK, EOS]); W.append([len(p)])
            a = chat(ask % (core + '.', '\u241f')); mark = enc('\u241f'); k = next(i for i in range(len(a)) if a[i:i + len(mark)] == mark or a[i + 1:i + len(mark)] == mark[1:] and len(mark) > 1)
            a = a[:k] + [r['h'], MASK, MASK, MASK] + a[k + len(mark):]; S.append(a + [MASK, EOS]); W.append([len(a)])
        yn = run(S, W)
        m = re.search(r'\b(that|who|which|whose|with|in|of|where)\b', core); full = few(q); pre = few(q[:m.end()], '')
        n0 = next(i for i in range(len(full)) if i >= len(pre) or full[i] != pre[i]); body = enc(q[:len(core)])
        qstart = next(i for i in range(len(full) - 1, -1, -1) if full[i:i + 3] == enc('Question: ' + q)[:3]); end = qstart + len(enc('Question: ' + core))
        span = list(range(max(n0, qstart + 1), end)); assert len(span) >= 2, (qid, core, n0, end)
        S = []
        for r in R:
            x = list(full)
            for i in span: x[i] = MASK
            S.append(x + enc(' ' + r['text']) + [EOS])
        bk = run(S, [span] * len(R)); truth = torch.tensor([full[i] for i in span])
        if shown < 3: print(repr(tok.decode(S[0][qstart:])), '| masked:', repr(tok.decode([full[i] for i in span])), '|', repr(tok.decode(run and a)[-160:]), flush=True); shown += 1
        for i, r in enumerate(R):
            d = lambda z: float(z[0][yes].logsumexp(0) - z[0][no].logsumexp(0))
            r.update(base=float(head[0][0][r['h']]), views=float(sum(h[0][r['h']] for h in head[1:5]) / 4), views_min=float(min(h[0][r['h']] for h in head[1:5])),
                     contrast=float(head[5][0][r['h']] - head[6][0][r['h']]), yesno=d(yn[2 * i]), yesno_open=d(yn[2 * i + 1]),
                     back=float(bk[i].gather(1, truth[:, None]).mean()))
    Path(out).write_text(json.dumps(rows)); print('DONE', len(rows), round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

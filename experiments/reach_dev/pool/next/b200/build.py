"""Builds the package of the B200: one card, one command, no reference answer inside. Run at the root of the repository:
PYTHONPATH=. python -W ignore -m experiments.reach_dev.pool.next.b200.build gop|test        test reads the chosen version from next/rule.json, or from the file named behind it; a third name is the folder to write to

Code of the two models and the locked SCOUT: from scout_run/b200_1card.tar.gz, byte for byte, without its data files. The launcher is the one of that package; only the names of the program and of the result folder change."""
import gzip, hashlib, io, json, sys, tarfile
from pathlib import Path
N = Path('experiments/reach_dev/pool/next'); HERE = N / 'b200'; OLD = 'experiments/reach_dev/pool/scout_run/b200_1card.tar.gz'


def prompts():
    """the two test sets as prompts only, and the proof that the model sees the same prompt as in the runs of the paper"""
    from types import SimpleNamespace as NS
    from src.data_utils import format_prompt, load_protocol
    from experiments.reach_dev.pool.confirm.plan import SAY, TAIL
    from experiments.reach_dev.pool.lfcode import run_night
    tok = NS(chat_template='x', apply_chat_template=lambda turns, **k: json.dumps([turns, sorted(k)], default=str)); proto = load_protocol('configs/r6_protocol.yaml'); out = {}
    for name, key in (('covtest', 'question'), ('inftest', 'query')):
        R = []
        for r in run_night.load(name):
            small = {'id': r['id'], key: r[key]}; item = dict(small, split='dev', dataset='coverageqa' if name == 'covtest' else 'infinity_chat')
            assert format_prompt(item, proto, mode='chat_template', tokenizer=tok) == format_prompt(r, proto, mode='chat_template', tokenizer=tok), r['id']
            R.append(small)
        out[name + '_prompts.jsonl'] = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in R).encode()
    R = [dict(r, question=r['question'].replace(TAIL, SAY)) for r in map(json.loads, out['covtest_prompts.jsonl'].decode().splitlines())]; assert all(SAY in r['question'] and TAIL not in r['question'] for r in R)  # as in confirm/arms.py
    return out | {'covsentence_prompts.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in R).encode()}


def build(what, rule=N / 'rule.json', folder=HERE):
    stage = dict(what=what) | (dict(rule=json.loads(Path(rule).read_text())) if what == 'test' else {}); name = dict(gop='b200_gop3', test='b200_test')[what]; files = {}  # gop, gop2: earlier packages (amendments 6 and 7); another name keeps the folders apart
    with tarfile.open(OLD) as t:
        for m in t.getmembers():
            n = m.name.split('/', 1)[1]
            if m.isfile() and (Path(n).suffix in ('.py', '.yaml') or n in ('requirements.txt', 'run_all.sh') or n.startswith('third_party/') and not n.endswith(('.jsonl', '.csv'))): files[n] = t.extractfile(m).read()
    s = files['run_all.sh'].decode(); assert s.count('experiments.reach_dev.pool.scout_run.') == 3
    files['run_all.sh'] = s.replace('experiments.reach_dev.pool.scout_run.', 'experiments.reach_dev.pool.next.b200.').replace('ket_qua_1card', name.replace('b200', 'ket_qua')).encode()
    for f in ('branch.py', 'write.py', 'method.py'): files[f'{N}/{f}'] = (N / f).read_bytes()
    for f in ('__init__.py', 'order.py', 'run.py', 'pack.py', 'b200_work.py'): files[f'{HERE}/{f}'] = (HERE / f).read_bytes()
    files[f'{HERE}/lists.py'], files[f'{HERE}/stage.json'], files['HUONG_DAN.md'] = (N / 'gpu/jobs/c1.py').read_bytes(), json.dumps(stage, indent=1).encode(), (HERE / f'HUONG_DAN_{what}.md').read_bytes()
    if what == 'test': files.update(prompts())
    else:
        for f in ('open_dev.jsonl', 'questions_dev.jsonl'): files[f] = (N / f).read_bytes()
    bad = [n for n, b in files.items() if n.endswith('.jsonl') and any(set(json.loads(l)) - {'id', 'half', 'question', 'query'} for l in b.decode().splitlines())]; assert not bad, bad  # the prompt and nothing else
    files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in sorted(files.items())).encode(); out = Path(folder) / (name + '.tar.gz')
    with out.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(files.items()):
            i = tarfile.TarInfo(f'{name}/{n}'); i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644; t.addfile(i, io.BytesIO(b))
    print(out, len(files), 'files', out.stat().st_size, 'bytes', hashlib.sha256(out.read_bytes()).hexdigest()[:16], '| data:', [n for n in files if n.endswith(('.jsonl', '.csv'))])


if __name__ == '__main__': build(*sys.argv[1:4])

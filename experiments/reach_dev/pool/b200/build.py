"""Packs everything the B200 run needs into one small archive. usage: python experiments/reach_dev/pool/b200/build.py        (from the project folder)
The Python files are found by following every import, also those inside functions, from the programs that run_all.sh starts."""
import ast, hashlib, io, subprocess, sys, tarfile
from pathlib import Path

ROOT, L = Path.cwd(), 'experiments/reach_dev/pool/lfcode/'
PIN = '4a7f3c2'  # the shared code OpenFirst was run with. From 88c5279 on, the sampler drops the probability tables when positions are ranked as in Det, and the control `opendet` reads them
START = [L + f for f in ('b200.py', 'b200_work.py', 'b200_arms.py', 'b200_plan.py', 'b200_report.py', 'run_open_dream.py')]
DATA = ['configs/split_manifest.json', 'configs/r6_protocol.yaml', 'data/short_answer_suite.jsonl', *map(str, sorted(Path('data/frozen').glob('*.jsonl'))), L + 'PREREG_FIRST.md', L + 'PREREG_B200.md',
        'third_party/MANIFEST.json', 'third_party/DAEDAL/models/LLaDA_DAEDAL.py', 'third_party/2-temps-dLLM/common/generation/generation.py', 'third_party/TAPS/src/llada_generate.py', 'third_party/EOSER-ASS-RL/eval/generate.py',
        'third_party/Suppress-Release-Decoding/srd/decoding.py']


def read(path):
    """what goes into the archive: the shared folders as they were at PIN, everything else as it is on the disk"""
    if Path(path).parts[0] in ('src', 'configs', 'data', 'third_party'):
        return subprocess.run(['git', 'show', f'{PIN}:{path}'], capture_output=True, check=True).stdout
    return Path(path).read_bytes()


def files(module):
    """the file of a module of this project, and the __init__ files on the way to it"""
    p, out = Path(*module.split('.')), []
    for q in (p.with_suffix('.py'), p / '__init__.py'):
        if q.exists():
            out.append(q)
    if out or p.is_dir():
        out += [d / '__init__.py' for d in p.parents if (d / '__init__.py').exists()]
    return out


def imports(path):
    for n in ast.walk(ast.parse(read(path))):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            here = '.'.join(Path(path).parent.parts[:len(Path(path).parent.parts) - n.level + 1]) if n.level else ''
            base = '.'.join(filter(None, (here, n.module)))
            yield base
            yield from (f'{base}.{a.name}' for a in n.names)


todo, code = [Path(p) for p in START], set()
while todo:
    p = todo.pop()
    if p not in code:
        code.add(p)
        todo += [q for m in imports(p) if m.split('.')[0] in ('src', 'experiments', 'scripts', 'third_party') for q in files(m)]
extra = [p for p in map(Path, sys.argv[1:])]
names = sorted({str(p) for p in (*code, *map(Path, DATA), *extra)})
box, out = 'openfirst_b200/', ROOT / 'experiments/reach_dev/pool/b200/openfirst_b200.tar.gz'
content = {n: read(n) for n in names}
for p in sorted(Path('deps/einops').rglob('*.py')) if Path('deps/einops').exists() else ():
    content[str(p)] = p.read_bytes()
for n in ('run_all.sh', 'requirements.txt', 'HUONG_DAN.md'):
    content[n] = (ROOT / 'experiments/reach_dev/pool/b200' / n).read_bytes()
bad = [n for n, b in content.items() if b'/Users/' in b]
content['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in sorted(content.items())).encode()
with tarfile.open(out, 'w:gz') as t:
    for n, b in sorted(content.items()):
        i = tarfile.TarInfo(box + n)
        i.size, i.mode, i.mtime = len(b), 0o755 if n.endswith('.sh') else 0o644, 1766500000
        t.addfile(i, io.BytesIO(b))
print(len(content), 'files,', round(out.stat().st_size / 1e6, 2), 'MB,', hashlib.sha256(out.read_bytes()).hexdigest()[:16])
print('home paths in:', bad or 'none')

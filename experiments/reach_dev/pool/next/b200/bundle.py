"""Build the two-stage B200 distribution from the frozen development implementation."""
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
from .build import HERE, N, prompts

FROZEN = 'b3d5f6175d21e0f6342b48386bc9f20ad42bb51382906fb5d1fbdefdb89d30c9'
sha = lambda b: hashlib.sha256(b).hexdigest()


def contents(rule=None):
    source = HERE / 'b200_gop3.tar.gz'
    if sha(source.read_bytes()) != FROZEN:
        raise ValueError('The frozen development package has changed.')
    with tarfile.open(source) as archive:
        files = {m.name.split('/', 1)[1]: archive.extractfile(m).read()
                 for m in archive if m.isfile()}
    old = sha(files.pop('SHA256SUMS'))
    stage = {'what': 'gop', 'legacy': old}
    for key in ('branch.py', 'write.py', 'method.py'):
        if files[str(N / key)] != (N / key).read_bytes():
            raise ValueError(f'{key} differs from the frozen version')
    if rule is not None:
        confirmed = json.loads((HERE / 'passed.json').read_text())
        locked = json.loads((HERE / 'B_opened.json').read_text())
        if not confirmed['passed'] or not rule == confirmed['rule'] == locked['rule'] == json.loads((N / 'rule.json').read_text()):
            raise ValueError('Test requires the rule confirmed on B.')
        stage = {'what': 'test', 'rule': rule}
        del files['questions_dev.jsonl'], files['open_dev.jsonl']
        files.update(prompts())
    for key in ('order.py', 'pack.py', 'run.py', 'b200_work.py', 'checkpoint.py', 'paired.py'):
        files[str(HERE / key)] = (HERE / key).read_bytes()
    files[str(HERE / 'stage.json')] = json.dumps(stage, sort_keys=True, indent=1).encode()
    files['HUONG_DAN.md'] = (HERE / ('B200.md' if rule is None else 'B200_test.md')).read_bytes()
    out = 'ket_qua_branch' if rule is None else 'ket_qua_branch_test'
    shell = files['run_all.sh'].decode().replace('ket_qua_gop3', out)
    shell = shell.replace('P=\nPID=', (HERE / 'modes.sh').read_text() + '\nP=\nPID=', 1)
    shell = shell.replace('if alive; then echo "Đang chạy sẵn, chỉ hiện log."; else',
                          'if alive; then echo "Đã chạy $(cat .mode). Lệnh mới chỉ xem log. Để đổi chế độ, dùng stop trước."; else')
    shell = shell.replace('echo 1 > run$P.exit;', 'echo "$BRANCH_MODE" > .mode; echo 1 > run$P.exit;')
    shell = shell.replace('bash run_all.sh [check|stop]', 'bash run_all.sh fast|full|check|stop|status|pack')
    files['run_all.sh'] = shell.replace('@OUT@', out).replace('@PHASE@', stage['what']).encode()
    for name, value in files.items():
        if name.endswith('.jsonl'):
            for line in value.splitlines():
                if set(json.loads(line)) - {'id', 'half', 'question', 'query'}:
                    raise ValueError(f'Unexpected prompt field in {name}')
    files['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(files.items())).encode()
    return files


def build(folder, rule=None):
    files = contents(rule)
    name = 'b200_branch' if rule is None else 'b200_branch_test'
    target = Path(folder) / (name + '.tar.gz')
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as f, gzip.GzipFile('', 'wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(files.items()):
            i = tarfile.TarInfo(f'{name}/{n}')
            i.size, i.mode = len(b), 0o755 if n.endswith('.sh') else 0o644
            t.addfile(i, io.BytesIO(b))
    tmp.replace(target)
    print(target, sha(target.read_bytes()))
    return target


if __name__ == '__main__':
    import sys
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('gop', 'test'))
    parser.add_argument('folder', type=Path, nargs='?', default=HERE)
    args = parser.parse_args()
    build(args.folder, json.loads((N / 'rule.json').read_text()) if args.stage == 'test' else None)

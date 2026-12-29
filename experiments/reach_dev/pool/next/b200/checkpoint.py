"""Validate the protocol, recover a torn write and import an explicitly selected gop3 checkpoint."""
import fcntl
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path


def key(r):
    return tuple(r[k] for k in ('model', 'data', 'arm', 'seed', 'id'))


def validate(r):
    def eight(xs):
        if not isinstance(xs, list) or len(xs) != 8 or not all(isinstance(t, str) for t in xs):
            raise ValueError('Expected eight drafts')
    m, level, arm, seed, i = key(r)
    if arm == 'lists':
        for name in ('a1', 's1', 'n1', 'a2'):
            row = r[name]
            if row['id'] != i or row.get('model', m) != m or row.get('seed', seed) != seed:
                raise ValueError(f'Mismatched {name} for {i}')
        eight(r['s1']['texts'])
        for k in ('light', 'fast'):
            x = r['n1'][k]
            if x['kind'] == 'tree':
                eight(x['texts'])
            elif x['kind'] != 'scout':
                raise ValueError(k)
            float(x['seconds'])
        if not isinstance(r['a2']['lists'], dict) or not isinstance(r['a1']['tree'], list):
            raise ValueError(i)
    elif arm == 'decode' and not r.get('same'):
        eight(r['texts'])
    elif arm == 'tree':
        if not isinstance(r['finished'], list) or 'short' not in r:
            raise ValueError(i)
    elif arm == 'branch':
        for group in ('scout', 'drafts'):
            for texts in r[group].values():
                eight(texts)


def scan(lines, allowed, dest=None, seeds=None):
    seen = set()
    for line in lines:
        if not line.endswith(b'\n'):
            continue
        r = json.loads(line)
        c = key(r)
        if c not in allowed or c in seen:
            raise ValueError(f'Unexpected or duplicate cell {c}')
        validate(r)
        if c[2] == 'branch':
            if seeds is None:
                from .order import SEEDS as seeds
            for k in ('scout', 'drafts'):
                if set(r[k]) != set(map(str, seeds[c[1]])):
                    raise ValueError(f'Wrong seeds for {c}')
        seen.add(c)
        if dest is not None:
            dest.write(line)
    return seen


def stamp():
    return hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest()


def plan():
    from . import order
    return {c for b, _ in order.ALL for c in order.planned(b)}


def resume(out, repair=False):
    marker, data = out / 'package.sha256', out / 'cells.jsonl'
    if marker.exists() and marker.read_text().strip() != stamp() or data.exists() and not marker.exists():
        raise SystemExit('Kết quả khác gói hoặc thiếu package.sha256. Không trộn.')
    if not data.exists():
        return set()
    with data.open('rb') as f:
        seen = scan(f, plan())
    if repair:
        with data.open('rb+') as f:
            end = f.seek(0, os.SEEK_END)
            while end:
                f.seek(max(0, end - 65536))
                part = f.read(min(65536, end))
                end -= len(part)
                if b'\n' in part:
                    end += part.rfind(b'\n') + 1
                    break
            f.truncate(end)
    return seen


def load_old(out, path):
    from . import order
    if order.STAGE['what'] != 'gop' or (out / 'cells.jsonl').exists():
        raise SystemExit('Chỉ nhập gop3 vào thư mục dev chưa có cells.jsonl.')
    out.mkdir(exist_ok=True)
    tmp = out / 'import.tmp'
    def copy(marker, lines):
        if marker.strip() != order.STAGE['legacy']:
            raise SystemExit('Sai phiên bản. Chỉ nhận gop3 gốc.')
        with tmp.open('wb') as f:
            return scan(lines, plan(), f)
    if path.name == 'cells.jsonl':
        lock = path.parent.parent / '.run.lock'
        if lock.exists():
            guard = lock.open('rb')
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with path.open('rb') as f:
            seen = copy(path.with_name('package.sha256').read_text(), f)
    else:
        with tarfile.open(path) as t:
            seen = copy(t.extractfile('ket_qua_gop3/package.sha256').read().decode(),
                        t.extractfile('ket_qua_gop3/cells.jsonl'))
    if not seen:
        raise SystemExit('Không có ô nào hoàn tất.')
    (out / 'package.sha256').write_text(stamp())
    tmp.replace(out / 'cells.jsonl')
    print('Đã nhập', len(seen), 'ô từ gop3.')


def main(out, action, *args):
    from . import order, pack
    out = Path(out)
    if action != 'status':
        lock = open('.run.lock', 'a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Đang chạy. Dùng status để xem tiến độ.')
    if action == 'import':
        if len(args) != 1:
            raise SystemExit('bash run_all.sh import PATH_TO_GOP3')
        load_old(out, Path(args[0]))
    have = resume(out)
    for b, label in order.ALL:
        want = set(order.planned(b))
        print(f'{b:3} {len(have & want):4}/{len(want)}  {label}')
    print(f'{len(have)}/{len(plan())} ô toàn bộ | mode {order.MODE}')
    if order.STAGE['what'] == 'test':
        print('BGE-M3', 'đã lưu' if (out / 'sims.json').exists() else 'chưa chạy hoặc chưa xong')
    if action == 'pack' and have:
        pack.main(out)


if __name__ == '__main__':
    main(*sys.argv[1:])

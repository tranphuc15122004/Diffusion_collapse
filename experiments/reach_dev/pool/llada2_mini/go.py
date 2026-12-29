"""LLaDA2.0-mini on the 95 test questions of CoverageQA: the 288 cells that the run on the RTX 3090 did not reach (PREREG_MINI.md).
The arms are the partner's code of commit d3a80d0, unchanged; every program with the model is a worker_3090.py. Start it again at any time: finished cells are kept.

usage: python -u go.py MODEL_FOLDER [OUT]      OUT/cells.jsonl  one line per question, arm and seed      OUT/failed.json  what could not be run, and why"""
import collections, hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path

MODEL, DATA, ARMS, TRIES = 'llada2_mini', 'covtest', ('llada2_det', 'llada2_ord20', 'llada2_openfirst'), 3
CODE = 'b9cac6e6f46473ed6aa5785ac57c1931ae8a68499b1149cf9e5c39b12015f47f'  # SHA-256 of modeling_llada2_moe.py in revision dad945c


def note(*a):
    print(time.strftime('%d/%m %H:%M:%S'), *a, flush=True)


def cells():
    """seed 505 on all questions; then the last question of seed 404, which the first run did not reach (it went question by question and ended after 94)"""
    from experiments.reach_dev.pool.supplement_3090 import datasets
    q = datasets.dataset_ids(DATA)
    assert len(q) == len(set(q)) == 95
    return [(DATA, a, s, i) for s, some in ((505, q), (404, q[-1:])) for i in some for a in ARMS]


def main(model, out='ket_qua_mini'):
    out = Path(out)
    out.mkdir(exist_ok=True)
    code = hashlib.sha256((Path(model) / 'modeling_llada2_moe.py').read_bytes()).hexdigest()
    if code != CODE and not os.environ.get('TRIAL'):
        raise SystemExit('DỪNG: thư mục model không phải phiên bản đã chốt.')
    path, plan = out / 'cells.jsonl', cells()
    if path.exists():  # a last line that was cut when the program was stopped
        text = path.read_bytes()
        path.write_bytes(text[:text.rfind(b'\n') + 1])
    have = {(r['data'], r['arm'], r['seed'], r['id']) for r in map(json.loads, path.open())} if path.exists() else set()
    todo, total, first = collections.deque(c for c in plan if c not in have), len(plan), len(have & set(plan))
    try:
        size = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0]) / 1024
    except (OSError, IndexError):
        size = 0
    count = max(1, int(os.environ.get('WORKERS') or size // 38))
    note(f'Bắt đầu: {len(todo)}/{total} ô còn thiếu, card {size:.0f} GB, {count} tiến trình')
    lock, tries, failed, seconds, file, start = threading.Lock(), collections.Counter(), {}, collections.defaultdict(list), path.open('a'), time.monotonic()
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

    def work(k):
        misses = 0
        while todo and misses < 3:
            born = time.monotonic()
            with open(out / 'workers.log', 'a') as log:
                p = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.reach_dev.pool.supplement_3090.worker_3090', MODEL, str(Path(model).resolve())],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
            line = p.stdout.readline()
            if not line:
                misses += 1
                note(f'Tiến trình {k} không nạp được model (mã {p.wait()}), lần {misses}. Xem workers.log.')
                time.sleep(20)
                continue
            misses, r = 0, json.loads(line)
            note(f"Tiến trình {k} đã nạp model sau {time.monotonic() - born:.0f} giây: {r['gigabytes']} GB, {r['device']}")
            while line:
                with lock:
                    if not todo or not seconds and sum(tries.values()) >= 6:  # six failures and nothing that worked: the fault is not in a question
                        break
                    c = todo.popleft()
                try:
                    p.stdin.write(json.dumps([c]) + '\n')
                    p.stdin.flush()
                    line = p.stdout.readline()
                except OSError:
                    line = ''
                r = json.loads(line) if line else dict(error=f'tiến trình dừng, mã {p.wait()}')
                with lock:
                    if 'row' in r:
                        file.write(json.dumps(r['row'], ensure_ascii=False) + '\n')
                        file.flush()
                        seconds[c[1]].append(r['row']['seconds'])
                        n = sum(map(len, seconds.values()))
                        if n <= 3 or n % 6 == 0 or first + n == total:
                            rate = (time.monotonic() - start) / n
                            note(f'{first + n}/{total} ô |', ', '.join(f'{a[7:]} {sum(v) / len(v):.0f} giây' for a, v in seconds.items()), f'| còn khoảng {rate * (total - first - n) / 60:.0f} phút | ô lỗi: {len(failed)}')
                        continue
                    tries[c] += 1
                    note('Lỗi ở', c, r['error'].strip().splitlines()[-1][:200])
                    if tries[c] < TRIES:
                        todo.append(c)
                    else:
                        failed['|'.join(map(str, c))] = r['error'][-900:]
            p.stdin.close()
            p.wait()
            if not seconds and sum(tries.values()) >= 6:
                return

    threads = [threading.Thread(target=work, args=(k + 1,)) for k in range(count)]
    for k, t in enumerate(threads):
        t.start()
        if k + 1 < len(threads):
            time.sleep(60)  # one after the other: each reads 32.5 GB
    for t in threads:
        t.join()
    (out / 'failed.json').write_text(json.dumps(failed, ensure_ascii=False, indent=1))
    left = total - first - sum(map(len, seconds.values()))
    note(f'CHƯA ĐỦ: còn thiếu {left} ô. Gõ lại để chạy tiếp.' if left else f'XONG. Đủ {total}/{total} ô.')
    raise SystemExit(bool(left))


if __name__ == '__main__':
    main(*sys.argv[1:3])

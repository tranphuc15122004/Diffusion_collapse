"""Rates the texts that are still missing: one program, one card at a time, no MPS. Run inside b200_cham. A card without progress for five minutes is given up and the next one is tried."""
import faulthandler, glob, json, os, signal, subprocess, sys, time
sys.path[:0] = [os.getcwd(), os.getcwd() + '/deps']
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200
from experiments.reach_dev.pool.next.rate import pack, plan
OUT, LIMIT = Path('ket_qua_cham'), int(os.environ.get('LIMIT') or 300); CELLS = OUT / 'cells.jsonl'; note = b200.note
KEYS = ('model', 'data', 'arm', 'seed', 'id')


def left():
    have = {tuple(r[k] for k in KEYS) for r in pack.rows(CELLS)}; return [c for c in plan.cells()[2] if c not in have]


def child(path):
    faulthandler.dump_traceback_later(LIMIT, exit=True); from experiments.reach_dev.pool.next.rate.judge import Judge
    note('nạp Prometheus'); judge = Judge('prometheus', path); todo = left()
    for k, c in enumerate(todo):
        faulthandler.dump_traceback_later(LIMIT, exit=True); T, start = plan.questions()['texts'][c[4]], time.monotonic(); rows = judge.rate(T); s = round(time.monotonic() - start, 2)
        row = dict(rates=[dict(id=t['id'], **r) for t, r in zip(T, rows, strict=True)], seconds=s, **dict(zip(KEYS, c)))
        with CELLS.open('a') as f: f.write(json.dumps(row, ensure_ascii=False) + '\n')
        note(f'xong {k + 1}/{len(todo)} ({s:.0f} giây)')


def mine():
    """programs of this folder only, by their working directory"""
    for p in glob.glob('/proc/[0-9]*'):
        try:
            if os.readlink(p + '/cwd') == os.getcwd() and ('next.rate.' in (cmd := open(p + '/cmdline').read()) or 'run_all.sh' in cmd) and int(p[6:]) not in (os.getpid(), os.getppid()): yield int(p[6:]), open(p + '/stat').read().rsplit(')', 1)[1].split()[0]
        except OSError: pass


def main():
    try: subprocess.run(['bash', 'run_all.sh', 'stop'], timeout=150)
    except subprocess.TimeoutExpired: note('Lệnh stop không trả lời')
    for pid, _ in list(mine()): note('Tắt tiến trình cũ', pid); os.kill(pid, signal.SIGKILL)
    time.sleep(5); old = [x for x in mine() if x[1] != 'Z']; note('Tiến trình cũ còn sót:', old or 'không')
    b200.Run(OUT).read('cells.jsonl'); note('Còn thiếu', len(left()), 'ô')  # cuts a half-written last line
    repo, rev, _ = plan.MODELS['prometheus']; path = b200.local(repo, rev) or next(str(Path(p).resolve()) for k in ('models', '*/models') for p in glob.glob(f"../{k}/{repo.split('/')[1]}") if b200.whole(p))
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60).stdout; note('Card, MB trống, % bận:', q.strip().splitlines())
    want = (os.environ.get('GPUS') or os.environ.get('CUDA_VISIBLE_DEVICES') or '').split(','); C = [l.split(', ') for l in q.strip().splitlines()]; C = sorted((c for c in C if want == [''] or c[0] in want), key=lambda c: -int(c[1]))
    env = {k: v for k, v in os.environ.items() if not k.startswith('CUDA_MPS')}; env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', CUDA_MPS_PIPE_DIRECTORY='/nonexistent')
    for card, free, _ in C:
        if not left() or int(free) < 24000: continue
        note('Dùng card', card); p = subprocess.Popen([sys.executable, '-u', __file__, path], env=dict(env, CUDA_VISIBLE_DEVICES=card)); size, last = CELLS.stat().st_size, time.monotonic()
        while p.poll() is None and time.monotonic() - last < LIMIT + 60:
            time.sleep(2)
            if CELLS.stat().st_size != size: size, last = CELLS.stat().st_size, time.monotonic()
        if p.poll() is None: p.kill(); note('Card', card, 'đứng im, bỏ')
        elif p.returncode: note('Card', card, 'dừng, mã', p.returncode)
    s = pack.main(OUT); note('XONG, gửi lại ket_qua_cham/ket_qua_cham.tar.gz' if not s['missing'] else f"CÒN THIẾU {s['missing']}, gửi lại toàn bộ chữ ở trên")


if __name__ == '__main__': child(sys.argv[1]) if len(sys.argv) > 1 else main()

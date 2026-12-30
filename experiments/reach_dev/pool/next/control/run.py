"""Runs plan.py on every card of the machine (or on GPUS), then the similarities of the long answers. No accepted answer is in the package. Stop at any time; the same command goes on where it stopped.
usage: python -u -m experiments.reach_dev.pool.next.control.run ket_qua_doi_chung      environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD, STUCK"""
import hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200, b200_plan as base
from experiments.reach_dev.pool.next.final import run as before
from . import pack, plan as order
note = b200.note


class Models(before.Models):
    def rest(self, missing): super().rest(missing + [('scorer', *base.SCORER, b200.local(*base.SCORER) or next((str(p.resolve()) for p in Path('..').glob(f"*/models/{base.SCORER[0].split('/')[1]}") if b200.whole(p)), None))])


def watch(runner, limit, pause=5):
    """ends a program of this run that has given no sign for `limit` seconds: the runner then hands its cells to another one. The run before stood still for half an hour at its last cells"""
    last = {}
    while True:
        time.sleep(pause); now = time.monotonic()
        for w in list(runner.workers):
            state = (w.ready, w.closing, tuple(w.open[:1])); old = last.get(w.p.pid)
            if old is None or old[0] != state: last[w.p.pid] = (state, now)
            elif now - old[1] > limit and w.p.poll() is None and (w.open or w.closing or not w.ready): note(f'Một tiến trình {w.name} đứng yên {limit:.0f} giây, dừng nó và giao việc cho tiến trình khác.'); w.p.kill(); last[w.p.pid] = (state, now)


def main(out='ket_qua_doi_chung'):
    out = Path(out); order.check(); b200.HERE = __package__ + '.'; before.order = order; base.MODELS = order.MODELS; base.cost = order.cost
    runner = b200.Run(out); stamp, marker = hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest(), out / 'package.sha256'
    if marker.exists() and marker.read_text() != stamp: raise SystemExit('Thư mục kết quả này của phiên bản khác. Không trộn kết quả.')
    marker.write_text(stamp); runner.read('cells.jsonl'); smoke = order.smoke(); blocks = [('tự kiểm', smoke)] + [(t, l) for (t, _), l in zip(order.LEVELS, order.cells())]
    cards = b200.cards(); cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8; models = Models()
    while models.loading and not models: time.sleep(2)

    def after(k): note('Xong', blocks[k][0]); pack.main(out)

    room = {c: b200.free(c)[0] for c in cards}; note('GB trống trên mỗi card:', {c: round(g) for c, g in room.items()}, '| nhân CPU:', cores)  # 22 GB for one worker
    slots = {c: max(1, min(8, int(os.environ.get('WORKERS') or 7), cores // len(cards), int((room[c] - 6) // 22))) for c in cards}; note('Bắt đầu, số tiến trình trên mỗi card:', slots)
    threading.Thread(target=watch, args=(runner, float(os.environ.get('STUCK') or 900)), daemon=True).start()
    runner.go([c for _, c in blocks], models, slots, 'cells.jsonl', after=after, title=lambda k: blocks[k][0])
    while models.loading: time.sleep(2)
    (out / 'models.json').write_text(json.dumps(dict(models), indent=1))
    if 'scorer' in models:
        note('Đo độ giống nhau của câu dài.'); r = subprocess.run([sys.executable, '-W', 'ignore', '-m', __package__ + '.similar', str(out), models['scorer']], env=dict(os.environ, CUDA_VISIBLE_DEVICES=cards[0], HF_HUB_OFFLINE='1'))
        if r.returncode: note('Đo độ giống nhau bị lỗi. Câu dài vẫn có đủ trong cells.jsonl.')
    else: note('Không có BGE-M3, câu dài sẽ đo sau:', models.lost.get('scorer'))
    state = pack.main(out)
    if state['needed']: raise SystemExit(f"CHƯA ĐỦ: {state['needed']}. Xem {out}/failed.json và workers.log.")
    note('XONG. Gửi lại tệp', out / f'{out.name}.tar.gz')


if __name__ == '__main__': main(*sys.argv[1:2])

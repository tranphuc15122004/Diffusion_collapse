"""Stop at any time; the same command goes on where it stopped. usage: python -u -m experiments.reach_dev.pool.next.warm_egi.run ket_qua_kiem_egi      environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD, STUCK"""
import hashlib, json, os, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200, b200_plan as base
from experiments.reach_dev.pool.next.control.run import watch
from experiments.reach_dev.pool.next.final import run as before
from . import pack, plan as order
note = b200.note


def main(out='ket_qua_kiem_egi'):
    out = Path(out); order.check(); b200.HERE = __package__ + '.'; before.order = order; base.MODELS = order.MODELS; base.cost = order.cost
    runner = b200.Run(out); stamp, marker = hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest(), out / 'package.sha256'
    if marker.exists() and marker.read_text() != stamp: raise SystemExit('Thư mục kết quả này của phiên bản khác. Không trộn kết quả.')
    marker.write_text(stamp); cards = b200.cards(); cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8; models = before.Models()
    while not all(m in models for m in order.TWO):
        if any(m in models.lost for m in order.TWO): raise SystemExit(f'Thiếu mô hình: {models.lost}')
        time.sleep(2)
    (out / 'models.json').write_text(json.dumps(dict(models), indent=1)); threading.Thread(target=watch, args=(runner, float(os.environ.get('STUCK') or 900)), daemon=True).start()
    slots = {c: max(1, min(8, int(os.environ.get('WORKERS') or 7), cores // len(cards), int((b200.free(c)[0] - 6) // 22))) for c in cards}; note('Bắt đầu, số tiến trình tối đa trên mỗi card:', slots)
    runner.go(order.cells(), models, slots, 'cells.jsonl', title=lambda k: order.TITLES[k]); state = pack.main(out)
    if state['have'] < state['need']: raise SystemExit(f'CHƯA ĐỦ: {state}. Xem {out}/failed.json và workers.log.')
    note('XONG. Gửi lại tệp', out / f'{out.name}.tar.gz')


if __name__ == '__main__': main(*sys.argv[1:2])

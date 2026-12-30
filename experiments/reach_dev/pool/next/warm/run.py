"""Two parts, started one after the other by run_all.sh. Stop at any time; the same command goes on where it stopped.
usage: python -u -m experiments.reach_dev.pool.next.warm.run ket_qua_prefix_t1 grid|clock      environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD, STUCK
grid     the trial on development questions, which has to pass, then every cell of plan.py
clock    seconds, with one program on a card and without MPS"""
import hashlib, json, os, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200, b200_plan as base
from experiments.reach_dev.pool.next.control.run import watch
from experiments.reach_dev.pool.next.final import run as before
from . import pack, plan as order
note = b200.note


def passed(runner):
    """the trial: every arm answers, and the new code at .6 writes the drafts of the old code"""
    R = {(r['model'], r['data'], r['arm'], r['seed'], r['id']): r for r in runner.read('trial.jsonl')}; bad = [f"{c[0]} {c[2]}: {str(runner.failed.get('|'.join(map(str, c)), 'thiếu')).splitlines()[-1][:200]}" for c in order.trial() if c not in R]
    for c, r in R.items():
        if len(r['texts'] if 'texts' in r else r['drafts']['909']) != 8: bad.append(f'{c[0]} {c[2]}: không đủ tám bản nháp')
        if c[2] == 'same06' and not r['same']: bad.append(f"{c[0]}: mã mới ở .6 KHÔNG ra đúng bản nháp của Prefix" + ('' if r['again'] else ' (Prefix chạy hai lần cũng không giống nhau: máy này không lặp lại được)'))
    if bad: raise SystemExit('CHẠY THỬ HỎNG, chưa chạy câu nào của tập test. Gửi lại scout.log và ket_qua_prefix_t1/workers.log.\n  ' + '\n  '.join(bad))
    note('Chạy thử đạt: mã mới ở nhiệt độ .6 ra đúng từng token của Prefix, trên cả hai mô hình.')


def main(out='ket_qua_prefix_t1', part='grid'):
    out = Path(out); order.check(); b200.HERE = __package__ + '.'; before.order = order; base.MODELS = order.MODELS; base.cost = order.cost
    runner = b200.Run(out); stamp, marker = hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest(), out / 'package.sha256'
    if marker.exists() and marker.read_text() != stamp: raise SystemExit('Thư mục kết quả này của phiên bản khác. Không trộn kết quả.')
    marker.write_text(stamp); cards = b200.cards(); cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8; models = before.Models()
    while not all(m in models for m in order.TWO):
        if any(m in models.lost for m in order.TWO): raise SystemExit(f'Thiếu mô hình: {models.lost}')
        time.sleep(2)
    (out / 'models.json').write_text(json.dumps(dict(models), indent=1)); threading.Thread(target=watch, args=(runner, float(os.environ.get('STUCK') or 900)), daemon=True).start()
    if part == 'grid':
        room = {c: b200.free(c)[0] for c in cards}; note('GB trống trên mỗi card:', {c: round(g) for c, g in room.items()}, '| nhân CPU:', cores)  # 22 GB for one worker
        slots = {c: max(1, min(8, int(os.environ.get('WORKERS') or 7), cores // len(cards), int((room[c] - 6) // 22))) for c in cards}
        if not set(order.trial()) <= runner.done('trial.jsonl'): note('Chạy thử trên hai câu phát triển.'); runner.go([order.trial()], models, {c: min(2, slots[c]) for c in cards}, 'trial.jsonl', title=lambda k: 'chạy thử')
        passed(runner); runner.tries.clear(); runner.bad.clear(); note('Bắt đầu, số tiến trình trên mỗi card:', slots)
        runner.go(order.cells(), models, slots, 'cells.jsonl', after=lambda k: (note('Xong', order.TITLES[k]), pack.main(out)), title=lambda k: order.TITLES[k])
    else: note('Đo giờ, mỗi card một tiến trình, không có MPS.'); runner.go([order.clock()], models, {c: 1 for c in cards[:2]}, 'timing.jsonl', title=lambda k: 'đo giờ')
    state = pack.main(out); short = {k: v['missing'] for k, v in state.items() if v['missing'] and (part == 'clock' or k != 'timing')}
    if short: note(f'CHƯA ĐỦ: {short}. Xem {out}/failed.json và workers.log.'); sys.exit(4)
    if part == 'clock': note('XONG. Gửi lại tệp', out / f'{out.name}.tar.gz')


if __name__ == '__main__': main(*sys.argv[1:3])

"""Runs plan.py on every card of the machine (or on GPUS), then the clock with one worker for each card, then the scores. Stop at any time; the same command goes on where it stopped.
usage: python -u -m experiments.reach_dev.pool.next.unified.run ket_qua_twig      environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD"""
import gzip, hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200, b200_plan as base
from experiments.reach_dev.pool.next.final import run as before
from . import pack, plan as order
note = b200.note
KEY = ('model', 'data', 'arm', 'seed', 'id')


class Models(before.Models):
    def rest(self, missing): super().rest(missing + ([] if 'scorer' in self else [('scorer', *base.SCORER, b200.local(*base.SCORER))]))


def reuse(out):
    """What an earlier run has written is copied, never written again: the part that travels in this package, and the folder of b200_cuoi if it is still next to this one"""
    have, n = {tuple(r[k] for k in KEY) for r in pack.rows(out / 'cells.jsonl')}, 0
    with gzip.open('have.jsonl.gz', 'rt', encoding='utf-8') as f: known = [json.loads(l) for l in f]
    with (out / 'cells.jsonl').open('a', encoding='utf-8') as f:
        for rows in (known, *(pack.rows(p) for p in sorted(Path('..').glob('*/ket_qua_cuoi/cells.jsonl')))):
            for r in rows:
                c = tuple(r[k] for k in KEY)
                if c in have or c[2] in (*order.OURS, *order.GONE) or c[1] not in order.questions() or c[4] not in order.questions()[c[1]]: continue
                f.write(json.dumps(dict(r, reused=True), ensure_ascii=False) + '\n'); have.add(c); n += 1
        for r in (r for n_ in ('b200_twig8', 'b200_twig7', 'b200_twig6', 'b200_twig5', 'b200_twig4', 'b200_twig3', 'b200_twig2', 'b200_twig') for r in pack.rows(Path(f'../{n_}/ket_qua_twig/cells.jsonl'))):  # the first packages of this version: the same law and the same drafts, only slower
            c = tuple(r[k] for k in KEY)
            if c[2] not in order.GONE and c not in have: f.write(json.dumps(dict(r, reused=True), ensure_ascii=False) + '\n'); have.add(c); n += 1
    note(f'Chép {n} ô đã có từ lượt trước.')


def main(out='ket_qua_twig'):
    out = Path(out); order.check(); b200.HERE = __package__ + '.'; base.MODELS = order.MODELS; base.cost = order.cost
    runner = b200.Run(out); stamp, marker = hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest(), out / 'package.sha256'
    if marker.exists() and marker.read_text() != stamp: raise SystemExit('Thư mục kết quả này của phiên bản khác. Không trộn kết quả.')
    marker.write_text(stamp); runner.read('cells.jsonl'); reuse(out); levels = order.cells(); smoke = order.smoke(); blocks = [('tự kiểm', smoke)] + [(t, l) for (t, _), l in zip(order.LEVELS, levels)]
    cards = b200.cards(); cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8; models = Models()
    while not all(m in models for m in order.TWO):
        if any(m in models.lost for m in order.TWO): raise SystemExit(f'Thiếu mô hình bắt buộc: {models.lost}')
        time.sleep(2)

    def after(k):
        note('Xong', blocks[k][0]); pack.main(out)
        if k: return
        bad = {c[:3]: runner.failed.get('|'.join(map(str, c)), '?') for c in set(smoke) - runner.done('cells.jsonl')}
        note(f'TỰ KIỂM: {len(bad)} nhánh hỏng.', *(f'\n  HỎNG {b}: {str(w).splitlines()[-1][:200]}' for b, w in sorted(bad.items())))

    room = {c: b200.free(c)[0] for c in cards}; note('GB trống trên mỗi card:', {c: round(g) for c, g in room.items()}, '| nhân CPU:', cores)  # 22 GB for one worker
    slots = {c: max(1, min(8, int(os.environ.get('WORKERS') or 7), cores // len(cards), int((room[c] - 6) // 22))) for c in cards}; note('Bắt đầu, số tiến trình trên mỗi card:', slots)
    runner.go([c for _, c in blocks], models, slots, 'cells.jsonl', after=after, title=lambda k: blocks[k][0]); (out / 'models.json').write_text(json.dumps(dict(models), indent=1))
    note('Đo giờ, mỗi card một tiến trình.'); runner.go([order.clock()], models, {c: 1 for c in cards}, 'timing.jsonl', title=lambda k: 'đo giờ')
    while models.loading: time.sleep(2)
    if 'scorer' in models:
        note('Đo độ giống nhau của câu dài.'); r = subprocess.run([sys.executable, '-W', 'ignore', '-m', __package__ + '.similar', str(out), models['scorer']], env=dict(os.environ, CUDA_VISIBLE_DEVICES=cards[0], HF_HUB_OFFLINE='1'))
        if r.returncode: note('Đo độ giống nhau bị lỗi. Câu dài vẫn có đủ trong cells.jsonl.')
    else: note('Không có BGE-M3, câu dài sẽ chấm sau:', models.lost.get('scorer'))
    note('Mọi ô đã xong. Bây giờ mới mở đáp án và chấm.'); r = subprocess.run([sys.executable, '-W', 'ignore', '-m', __package__ + '.score', str(out)], env=dict(os.environ, CUDA_VISIBLE_DEVICES='')); state = pack.main(out)
    if r.returncode: raise SystemExit(f'Chấm bị lỗi, số liệu thô vẫn đủ trong {out}/{out.name}.tar.gz.')
    if state['needed']: raise SystemExit(f"CHƯA ĐỦ ở hai mô hình chính: {state['needed']}. Xem {out}/failed.json và workers.log.")
    if state['missing']: note('Thiếu ở mô hình phụ (không bắt buộc):', state['missing'])
    note('XONG. Kết quả ở', out / 'KET_QUA.md', '. Gửi lại tệp', out / f'{out.name}.tar.gz')


if __name__ == '__main__': main(*sys.argv[1:2])

"""Runs order.py on one card with LLaDA and Dream. Stop at any time; the same command goes on where it stopped.
usage: python -u -m experiments.reach_dev.pool.next.b200.run ket_qua_moi      environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD"""
import hashlib, json, os, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200, b200_plan as base
from . import order, pack, checkpoint, paired

note = b200.note


class Models(b200.Models):
    """the two models; what is not on the machine is downloaded in the background"""
    def __init__(self):
        dict.__init__(self); self.lost, self.busy, missing = {}, True, []
        for name in order.MODELS:
            repo, rev, *_ = base.MODELS[name]; path = b200.local(repo, rev)
            if path: self[name] = path; note(f'Có sẵn {repo}: {path}')
            else: missing.append((name, repo, rev))
        threading.Thread(target=self.bring, args=(missing,), daemon=True).start()


def main(out='ket_qua_moi'):
    out = Path(out); order.check(); b200.HERE = __package__ + '.'; base.MODELS = {m: base.MODELS[m] for m in order.MODELS}; base.cost = order.cost
    checkpoint.resume(out, repair=True)
    runner = b200.Run(out); stamp, marker = hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest(), out / 'package.sha256'
    if marker.exists() and marker.read_text() != stamp: raise SystemExit('Thư mục kết quả này của phiên bản khác. Không trộn kết quả.')
    marker.write_text(stamp)
    state = pack.main(out)
    if state['complete']:
        return note('Đã đủ từ trước.')
    if state['generated']:
        paired.embed(out)
        pack.main(out)
        return note('Đã hoàn tất BGE-M3.')
    if order.STAGE['what'] == 'test':
        (out / 'sims.json').unlink(missing_ok=True)
    cards = b200.cards(); cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8; models = Models()
    while not all(m in models for m in order.MODELS):
        if any(m in models.lost for m in order.MODELS): raise SystemExit(f'Thiếu mô hình bắt buộc: {models.lost}')
        time.sleep(2)

    smoke = order.smoke(); blocks = [('tự kiểm: mỗi nhánh một ô', smoke)] + [(f'{b}: {title}', order.cells(b)) for b, title in order.BLOCKS]  # the first is the most important; all in one go, so that no model is loaded twice

    def after(k):
        note('Xong', blocks[k][0]); pack.main(out)
        if k: return
        bad = {c[:3]: runner.failed.get('|'.join(map(str, c)), '?') for c in set(smoke) - runner.done('cells.jsonl')}
        note(f'TỰ KIỂM: {len(smoke) - len(bad)}/{len(smoke)} nhánh chạy được.', *(f'\n  HỎNG {b}: {str(w).splitlines()[-1][:200]}' for b, w in sorted(bad.items())))

    slots = {c: max(1, min(6, int(os.environ.get('WORKERS') or 6), cores // len(cards), int((b200.free(c)[0] - 6) // (b200.NEED + 2)))) for c in cards}; note('Bắt đầu, số tiến trình trên mỗi card:', slots)
    runner.go([c for _, c in blocks], models, slots, 'cells.jsonl', after=after, title=lambda k: blocks[k][0]); (out / 'models.json').write_text(json.dumps(dict(models), indent=1)); state = pack.main(out)
    if state['generated'] and not state['complete'] and order.STAGE['what'] == 'test':
        note('Đã lưu mọi bản nháp. Đang tính cosine bằng BGE-M3.')
        paired.embed(out)
        state = pack.main(out)
    if not state['complete']: raise SystemExit(f"CHƯA ĐỦ: còn thiếu {state['missing']}. Xem {out}/failed.json và workers.log.")
    note('XONG. Gửi lại tệp', out / f'{out.name}.tar.gz')


if __name__ == '__main__': main(*sys.argv[1:2])

"""Runs order.py on one card with LLaDA and Dream. Stop at any time; the same command goes on where it stopped.
usage: python -u -m experiments.reach_dev.pool.scout_run.run ket_qua_1card      environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD

out/cells.jsonl  one line per question, arm, seed and model      out/BANG.md, out/<name>.tar.gz  written by pack.py after every step      out/sims.json  similarities of the open-ended answers"""
import hashlib, itertools, json, os, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200, b200_plan as base
from . import order, pack

note = b200.note
LONG = dict(most=5, need=28.)  # E reads five passages in every prompt


class Models(b200.Models):
    """the two models; what is not on the machine is downloaded in the background. The scorer of open-ended text is looked for at the end"""
    def __init__(self):
        dict.__init__(self)
        self.lost, self.busy, missing = {}, True, []
        for name in order.MODELS:
            repo, rev, *_ = base.MODELS[name]
            path = b200.local(repo, rev)
            if path:
                self[name] = path
                note(f'Có sẵn {repo}: {path}')
            else:
                missing.append((name, repo, rev))
        threading.Thread(target=self.bring, args=(missing,), daemon=True).start()


def similarities(out):
    """BGE-M3 similarities of the eight texts of every open-ended cell that SCOUT wrote, as in the partner's scoring; not needed to go on"""
    from experiments.reach_dev.pool.lfcode import b200_report
    path = out / 'sims.json'
    S = json.loads(path.read_text()) if path.exists() else {}
    rows = [r for r in pack.rows(out / 'cells.jsonl') if r['data'] == base.INF and not r.get('same')]
    if all(b200_report.key(r) in S for r in rows):
        return
    repo, rev = base.SCORER
    folder = b200.local(repo, rev) or b200.fetch(repo, rev)
    b200_report.similar(rows, S, folder)
    path.write_text(json.dumps(S))
    note(f'Đã chấm độ giống nhau của {len(rows)} ô mở.')


def main(out='ket_qua_1card'):
    out = Path(out)
    order.check()
    b200.HERE = __package__ + '.'
    base.MODELS = {m: base.MODELS[m] for m in order.MODELS}
    base.cost = order.cost
    runner = b200.Run(out)
    stamp, marker = hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest(), out / 'package.sha256'
    if marker.exists() and marker.read_text() != stamp:
        raise SystemExit('Thư mục kết quả này của phiên bản khác. Không trộn kết quả.')
    marker.write_text(stamp)
    if pack.main(out)['complete']:
        return note('Đã đủ từ trước.')
    cards = b200.cards()
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8
    models = Models()
    while not all(m in models for m in order.MODELS):
        if any(m in models.lost for m in order.MODELS):
            raise SystemExit(f'Thiếu mô hình bắt buộc: {models.lost}')
        time.sleep(2)

    def stage(blocks, most=6, need=23.):
        """blocks: (title, cells), the first is the most important. most: programs side by side. need: free GB before one more is started"""
        b200.NEED = need
        slots = {c: max(1, min(most, int(os.environ.get('WORKERS') or most), cores // len(cards), int((b200.free(c)[0] - 6) // (need + 2)))) for c in cards}
        note('Bắt đầu:', '; '.join(n for n, _ in blocks), '| tiến trình', slots)
        runner.go([c for _, c in blocks], models, slots, 'cells.jsonl', after=lambda k: note('Xong', blocks[k][0]), title=lambda k: blocks[k][0])
        (out / 'models.json').write_text(json.dumps(dict(models), indent=1))
        return pack.main(out)

    smoke = order.smoke()
    stage([('tự kiểm: mỗi nhánh một ô', smoke)])
    bad = {c[:3]: runner.failed.get('|'.join(map(str, c)), '?') for c in set(smoke) - runner.done('cells.jsonl')}
    note(f'TỰ KIỂM: {len(smoke) - len(bad)}/{len(smoke)} nhánh chạy được.', *(f'\n  HỎNG {b}: {str(w).splitlines()[-1][:200]}' for b, w in sorted(bad.items())))
    for long, group in itertools.groupby(order.BLOCKS, key=lambda b: b[0][0] == 'E'):
        for part in ([[b] for b in group] if long else [list(group)]):  # E1 and E2 are long: each is packed on its own
            stage([(f'{b}: {title}', order.cells(b)) for b, title in part], **(LONG if long else {}))
            if order.MAIN in [b for b, _ in part]:
                try:
                    similarities(out)
                except Exception as e:
                    note('Chưa chấm được độ giống nhau, có thể làm sau trên máy khác:', str(e)[:200])
                pack.main(out)
                note('PHẦN CHÍNH XONG. Còn lại là seed thứ hai của 201 cặp câu.')
    state = pack.main(out)
    if not state['complete']:
        raise SystemExit(f"CHƯA ĐỦ: còn thiếu {state['missing']}. Xem {out}/failed.json và workers.log.")
    note('XONG.')


if __name__ == '__main__':
    main(*sys.argv[1:2])

"""Runs the part of order.py that belongs to one card. Stop at any time; the same command goes on where it stopped.
usage: python -u -m experiments.reach_dev.pool.scout_run.run ket_qua_1 | ket_qua_2 | ket_qua      environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD as before

ket_qua/cells.jsonl  LLaDA and Dream      ket_qua/mini.jsonl  LLaDA2.0-mini      ket_qua/timing.jsonl  level C, alone on the card"""
import contextlib, hashlib, io, itertools, json, os, shutil, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200
from experiments.reach_dev.pool.scout_batch import plan, report
from . import order, pack

note = b200.note


class Models(b200.Models):
    """the models of this card only; what is not on the machine is downloaded in the background"""
    def __init__(self):
        dict.__init__(self)
        self.lost, self.busy, missing = {}, True, []
        for name, (repo, rev, *_) in b200.plan.MODELS.items():
            path = b200.local(repo, rev)
            if path:
                self[name] = path
                note(f'Có sẵn {repo}: {path}')
            else:
                missing.append((name, repo, rev))
        threading.Thread(target=self.bring, args=(missing,), daemon=True).start()


def next_waits(card):
    """package 2 is waiting for this card: its launcher renews this file twice a minute"""
    return any(time.time() - p.stat().st_mtime < 180 for p in Path('..').glob(f'b200_goi2*/dang_cho_{card or 0}'))


def main(out='ket_qua'):
    out = Path(out)
    order.check()
    card = order.part(out)
    main_models = [m for m in order.CARDS[card] if m != order.MINI]
    note(f"Phần {card or 'đầy đủ'}: {', '.join(order.CARDS[card])}")
    b200.HERE = __package__ + '.'
    b200.plan.MODELS = {k: order.REPO if k == order.MINI else b200.plan.MODELS[k] for k in order.CARDS[card]}
    b200.plan.cost = lambda m, d, a: 12 if m == order.MINI or d == 'E' else 18 if d == 'T' else 4
    fetch, local = b200.fetch, b200.local

    def careful(repo, rev):
        if repo == order.REPO[0] and shutil.disk_usage('.').free < 42e9 and not os.environ.get('NO_DOWNLOAD'):
            raise RuntimeError('LLaDA2.0-mini cần khoảng 40 GB đĩa trống')
        return fetch(repo, rev)

    def exact(repo, rev):
        path = local(repo, rev)
        if path and repo == order.REPO[0] and hashlib.sha256((Path(path) / 'modeling_llada2_moe.py').read_bytes()).hexdigest() != order.CODE:
            note('Bản LLaDA2.0-mini có sẵn trên máy khác phiên bản đã chốt nên không dùng.')
            return None
        return path
    b200.fetch, b200.local = careful, exact
    runner = b200.Run(out)
    stamp, marker = plan.hashkey(Path('SHA256SUMS').read_text()), out / 'package.sha256'
    if marker.exists() and marker.read_text() != stamp:
        raise SystemExit('Thư mục kết quả này của phiên bản khác. Không trộn kết quả.')
    marker.write_text(stamp)
    if pack.main(out)['complete']:
        return note('Đã đủ từ trước.')
    cards = b200.cards()
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8
    models = Models()
    while not all(m in models for m in main_models):
        if any(m in models.lost for m in main_models):
            raise SystemExit(f'Thiếu mô hình bắt buộc: {models.lost}')
        time.sleep(2)

    def stage(blocks, most=6, need=23., dest='cells.jsonl', after=lambda k: None):
        """blocks: (name, cells) in order. most: programs side by side. need: free GB before one more is started"""
        names = [n for n, _ in blocks]
        b200.NEED = need
        slots = {c: max(1, min(most, int(os.environ.get('WORKERS') or most), cores // len(cards), int((b200.free(c)[0] - 6) // (need + 2)))) for c in cards}
        note('Bắt đầu:', ', '.join(names), '| tiến trình', slots)

        def closed(k):
            note('Xong', names[k])
            after(k)
        runner.go([c for _, c in blocks], models, slots, dest, after=closed, title=lambda k: names[k])
        (out / 'models.json').write_text(json.dumps(dict(models), indent=1))
        pack.main(out)

    def tried(k):
        if k == 0:
            bad = {c[:3]: runner.failed.get('|'.join(map(str, c)), '?') for c in set(smoke) - runner.done('cells.jsonl')}
            note(f'TỰ KIỂM: {len(smoke) - len(bad)}/{len(smoke)} nhánh chạy được.', *(f'\n  HỎNG {b}: {str(w).splitlines()[-1][:200]}' for b, w in bad.items()))
    smoke = order.smoke(card)
    stage([('tự kiểm', smoke)] + [(k, order.cells(k, card)) for k in order.FIRST], after=tried)
    with contextlib.redirect_stdout(io.StringIO()):
        report.pilot(out)
    mine = [l for l in (out / 'pilot.txt').read_text().splitlines() if l.split()[1] in main_models]  # the other model runs on the other card
    (out / 'pilot.txt').write_text('\n'.join(mine) + '\n')
    note('Lượt thử:', '; '.join(mine))
    pilot = (out / 'pilot.txt').read_text()
    turn, extra = order.arrange(pilot), order.arrange(pilot, order.EXTRA)
    note('Thứ tự tiếp theo:', ' '.join(f'{k}{s or ""}' for k, s in turn), 'C, rồi các seed thêm', ' '.join(f'{k}{s}' for k, s in extra))
    third = lambda: stage([('LLaDA2.0-mini', order.mini(card))], most=4, need=40., dest='mini.jsonl')
    waiting = order.MINI in order.CARDS[card]
    for long, blocks in itertools.groupby(turn, key=lambda b: b[0] == 'E'):  # E has long prompts: fewer programs at once
        if waiting and (order.MINI in models or order.MINI in models.lost):
            third()
            waiting = False
        stage([(f'{k}{s or ""}', order.cells(k, card, s)) for k, s in blocks], **(dict(most=5, need=28.) if long else {}))
    if waiting:
        third()
    note('Đo thời gian: một tiến trình, một mình trên card.')
    for m in main_models:
        runner.go([[c for c in order.cells('C', card) if c[0] == m]], models, {cards[0]: 1}, 'timing.jsonl', title=lambda k: 'C ' + m)
    pack.main(out)
    note('PHẦN CHÍNH XONG. Từ đây là các seed thêm.')
    for k, s in extra:
        if next_waits(card):
            note('Nhường card cho gói 2. Các seed thêm còn lại chạy khi gói 2 xong, hoặc khi gõ lại lệnh của gói này.')
            pack.main(out)
            return
        stage([(f'{k}{s}', order.cells(k, card, s))])
    try:
        report.main(out)
    except SystemExit:
        pass  # it counts the cells of both cards; pack.main below counts those of this one
    except Exception as e:
        note('Bảng chi tiết chưa làm được:', str(e)[:300])
    for name in ('ket_qua_scout.tar.gz', 'incomplete.tar.gz', 'RESULT_SHA256'):  # everything goes into one file
        (out / name).unlink(missing_ok=True)
    state = pack.main(out)
    if not state['complete']:
        raise SystemExit(f"CHƯA ĐỦ: còn thiếu {state['missing']}. Xem {out}/failed.json và workers.log.")
    note('XONG.')


if __name__ == '__main__':
    main(*sys.argv[1:2])

"""Runs PREREG_CONFIRM.md with the runner of lfcode/b200.py: several workers on one card, finished cells are kept, a second start goes on where the first one stopped.
usage: python -u -m experiments.reach_dev.pool.confirm.run out          environment: HOURS=6 (stops by itself after that time), SKIP='T' (more levels to leave out, by their codes in PREREG_CONFIRM.md; the finished ones of plan.DONE are always left out), GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD, as for lfcode/b200.py"""
import os, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200
from experiments.reach_dev.pool.confirm import plan

START = time.monotonic()
LATE = {'Đo thời gian: một tiến trình, chạy một mình trên card.': 'Đang viết bảng.', 'bỏ qua vì không có mô hình': 'chưa chạy vì hết giờ', 'Bỏ mô hình': 'Ngừng giao câu mới cho', 'Xong mức': 'Dừng ở mức', 'XONG.': 'HẾT GIỜ, chưa chạy hết. Gõ lại đúng lệnh cũ để chạy nốt.'}


def main(out='ket_qua_chay_not'):
    name = Path(out).name
    names = {'BANG_B200': 'BANG_XAC_NHAN', 'ket_qua_b200': name, 'b200.log': 'xac_nhan.log', 'ket_qua/workers': name + '/workers'}
    hours, late, say = float(os.environ.get('HOURS') or 6), [], b200.note
    plan.install(os.environ.get('SKIP') or '')

    class Models(b200.Models):
        def __init__(self):
            super().__init__()
            t = threading.Timer(max(0., hours * 3600 - (time.monotonic() - START)), self.stop)
            t.daemon = True
            t.start()

        def stop(self):
            """no new cells: the runner drops what waits for a model that is lost, lets the running cells end, and writes the tables"""
            late.append(True)
            for m in plan.base.TWO:
                self.lost[m] = f'hết {hours:g} giờ đã đặt'

    def note(*a):
        a = [str(x) for x in a]
        for old, new in {**names, **(LATE if late else {})}.items():
            a = [x.replace(old, new) for x in a]
        say(*a)
    b200.HERE, b200.Models, b200.note = __package__ + '.', Models, note
    note(f'Tự dừng sau {hours:g} giờ kể từ bây giờ. Đổi bằng HOURS=... đặt trước lệnh.' + (f" Bỏ các mức: {os.environ['SKIP']}." if os.environ.get('SKIP') else ''))
    note(f"Chỉ chạy phần còn thiếu: {', '.join(plan.code(t) for t, _ in plan.base.LEVELS)}. Đã xong từ lượt trước nên bị khoá: {', '.join(plan.DONE.split())}.")
    b200.main(out)


if __name__ == '__main__':
    main(*sys.argv[1:2])

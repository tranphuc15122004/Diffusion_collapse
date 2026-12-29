"""One resumable B200 job, including both predeclared QAMPARI comparisons."""
import json
import os
from pathlib import Path
import sys
import threading
import time
from experiments.reach_dev.pool.lfcode import b200
from experiments.reach_dev.pool.qampari import joint

def main(out='ket_qua_main'):
    out=Path(out)
    if os.environ.get('SKIP'):
        raise SystemExit('Gói chung chạy đúng 6 mức. Hãy bỏ biến SKIP.')
    hours = float(os.environ.get('HOURS') or 6)
    if not 0<hours<1e5:
        raise SystemExit('HOURS phải dương.')
    joint.install()
    b200.HERE = __package__+'.'
    raw_note = b200.note
    def note(*args):
        if args and str(args[0]).startswith('XONG.'):
            return
        raw_note(*(str(x).replace('b200.log','main.log').replace('ket_qua/workers',out.name+'/workers') for x in args))
    b200.note=note
    class Models(b200.Models):
        def __init__(self):
            super().__init__()
            timer = threading.Timer(hours*3600, self.stop)
            timer.daemon=True
            timer.start()
        def stop(self):
            note('Hết thời gian, lưu tiến độ. Chạy lại cùng lệnh để tiếp tục.')
            for m in joint.base.TWO:
                self.lost[m]=f'hết {hours:g} giờ đã đặt'
    class Run(b200.Run):
        def tables(self,card,wait=False):
            # Avoid incomplete snapshots while workers are appending records.
            if wait:
                super().tables(card,wait=True)
                if self.report.returncode:
                    raise SystemExit(f'Lỗi tạo bảng. Xem {self.out}/report.log. Chạy lại sẽ giữ các ô đã lưu.')
    b200.Run, b200.Models, b200.note = Run, Models, note
    note('OpenFirst · 9268 ô, 6 mức. S S2 F T Q2 Q1. Giới hạn',hours,'giờ.')
    # Rebuild a final archive after an interruption without loading either model again.
    if (out/'cells.jsonl').exists():
        run = Run(out)
        done = run.done('cells.jsonl')
        needed = set(joint.prepare()[1].values())
        if done-needed:
            raise SystemExit('Thư mục chứa dữ liệu của gói khác.')
        note(f'Đã lưu {len(done)}/{len(needed)} ô.')
        if done==needed and run.done('timing.jsonl')==joint.timing_keys():
            from experiments.reach_dev.pool.qampari.b200_report import main as report
            report(out)
            note('Đã đủ, không chạy lại. Kết quả', out/(out.name+'.tar.gz'))
            return
    b200.main(str(out))
    status=json.loads((out/'status.json').read_text())
    if not status['complete']:
        raise SystemExit(f"CHƯA ĐỦ {status['have']}/{status['need']} ô và {status['timing']}/48 ô đo giờ. Kiểm tra failed.json và workers.log, chạy lại cùng lệnh.")
    note('XONG. Đã đủ 9268 ô và 48 ô đo giờ. Kết quả',out/(out.name+'.tar.gz'))

if __name__=='__main__':
    main(*sys.argv[1:2])

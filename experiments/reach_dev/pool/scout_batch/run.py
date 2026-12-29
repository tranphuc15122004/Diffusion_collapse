"""Start a resumable batch, then isolate each model for latency measurements."""
import json,os,sys,time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200
from . import plan,report
note=b200.note

def run(out='ket_qua_scout'):
    out=Path(out)
    plan.check()
    b200.HERE=__package__+'.'
    b200.plan.MODELS={k:b200.plan.MODELS[k] for k in plan.MODELS}
    b200.plan.cost=lambda m,d,a: 18 if d=='T' else 9 if d=='E' else 4
    runner=b200.Run(out)
    stamp=plan.hashkey(Path('SHA256SUMS').read_text())
    marker=out/'package.sha256'
    if marker.exists() and marker.read_text()!=stamp: raise SystemExit('Khác phiên bản gói. Không trộn kết quả.')
    marker.write_text(stamp)
    targets={'cells.jsonl':[k for k in plan.SIZES if k!='C'],'timing.jsonl':['C']}
    complete=True
    for dest,levels in targets.items():
        have=runner.done(dest)
        need={c for k in levels for c in plan.cells(k)}
        if have-need: raise SystemExit('Checkpoint chứa dữ liệu khác.')
        complete &= have==need
        note(dest,len(have),'/',len(need))
    if complete:
        report.main(out)
        return
    cards=b200.cards()
    cores=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 8
    slots={c:max(1,min(6,int(os.getenv('WORKERS') or 6),cores//len(cards),int((b200.free(c)[0]-6)//25))) for c in cards}
    note('GPU và số worker',slots)
    models=b200.Models()
    while not all(m in models for m in plan.MODELS):
        if models.lost: raise SystemExit(f'Lỗi nạp model {models.lost}')
        time.sleep(2)
    (out/'models.json').write_text(json.dumps(dict(models),indent=2))
    def stage(levels,how=slots):
        note('Chạy',levels)
        runner.go([plan.cells(k) for k in levels],models,how,'cells.jsonl',
                  after=lambda k:note('Đã xử lý',levels[k]),title=lambda k:levels[k])
    stage(['P-A','P-Q'])
    report.pilot(out)
    stage(['R','T','A','B','F','Q'])
    stage(['E'],{c:min(3,n) for c,n in slots.items()})
    note('Đo C riêng, một worker trên một card.')
    for model in plan.MODELS:
        jobs=[c for c in plan.cells('C') if c[0]==model]
        runner.go([jobs],models,{cards[0]:1},'timing.jsonl',title=lambda k:'C '+model)
    report.main(out)

if __name__=='__main__': run(*sys.argv[1:])

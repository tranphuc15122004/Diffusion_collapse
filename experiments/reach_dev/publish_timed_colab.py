"""Colab VM only. Write a human-readable progress report and a final archive on the mounted Drive."""
from pathlib import Path
import json
import os
import shutil
import tarfile
import time

root=Path('/content/pac18')
run=root/'timed18'
dest=Path('/content/drive/MyDrive/Diffusion_collapse/llada_timed_20261218')

def put(path, data):
    tmp=path.with_suffix('.part')
    tmp.write_bytes(data)
    os.replace(tmp,path)

def render(r):
    names=dict(decline='Decline',first1='First t=1',first4='First t=4',risk='Risk',v2='RCD v2',pac='PAC',
               rcd05='RCD-05',det='Strict Det',current='Current',tlc10='TLC10',m3='M3',pl15='PL15',egi='EGI')
    lines=['# LLaDA-8B-Instruct · CoverageQA DEV','',
           f"Đã đối chiếu {r['n']}/60 cặp câu và seed có đủ cả ba phương pháp mới. Mỗi cặp có 8 mẫu cho mỗi phương pháp.",
           '', 'Decline tăng xác suất ghi vị trí còn mask đầu tiên khi các phương án từ vựng bắt đầu thu hẹp. First thực hiện can thiệp ở bước thứ hai hoặc thứ năm. Mốc t bắt đầu từ 0. Cả ba giữ KL tối đa 0,75 nat và chỉ can thiệp một lần trong 32 bước.',
           '', '| Phương pháp | Accuracy | Recall@8 | Nhóm đúng mỗi câu |','|---|---:|---:|---:|']
    for arm,s in sorted(r['arms'].items(),key=lambda z:-z[1]['metrics']['recall8']['mean']):
        m=s['metrics']
        lines.append(f"| {names[arm]} | {m['accuracy']['mean']:.2%} | {m['recall8']['mean']:.3%} | {m['correct_groups']['mean']:.3f} |")
    lines.extend(['','## So sánh ghép cặp','',
                  'Hai cột đầu tính bằng điểm phần trăm. Cột cuối tính bằng nhóm đúng mỗi câu khi hai bên được cân bằng số lượt đúng. Khoảng tin cậy 95% lấy bằng bootstrap theo câu. Kết quả thăm dò trên DEV, chưa hiệu chỉnh đa so sánh.',
                  '','| A trừ B | ΔAccuracy | ΔRecall@8 | ΔEqual-hit |','|---|---:|---:|---:|'])
    for pair,s in r['comparisons'].items():
        a,b=pair.split('-')
        def fmt(k):
            m=s['metrics'][k]
            scale=1 if k=='equal_hit' else 100
            return f"{scale*m['mean']:+.3f} [{scale*m['ci95'][0]:+.3f}, {scale*m['ci95'][1]:+.3f}]"
        lines.append(f"| {names[a]} − {names[b]} | {fmt('accuracy')} | {fmt('recall8')} | {fmt('equal_hit')} |")
    lines.extend(['','## Thời điểm can thiệp',''])
    for a in ('decline','first1','first4'):
        v=r['arms'][a]
        lines.append(f"- {names[a]} bật ở {v['metrics']['active']['mean']:.1%} lượt. Số lượt theo t là {v['steps']}.")
    return ('\n'.join(lines)+'\n').encode()

def finish():
    tmp=root/'timed18_final.tmp'
    with tarfile.open(tmp,'w:gz') as f:
        for p in sorted(run.rglob('*')):
            if p.is_file() and p.suffix in ('.json','.log','.md'):
                f.add(p,arcname=p.relative_to(root))
        for module in ('timed','rollout','compare','policy'):
            f.add(root/'experiments/reach_dev'/(module+'.py'),arcname='method/'+module+'.py')
    os.replace(tmp,root/'timed18_final.tar.gz')
    if dest.is_dir():
        put(dest/'timed18.tar.gz',(root/'timed18_final.tar.gz').read_bytes())

last=0
for i in range(180):
    try:
        state=json.loads((run/'progress.json').read_text())
        report=json.loads((run/'report.json').read_text())
        done=state['state'] in ('COMPLETE','FAILED')
        if last!=report['n'] or done:
            md=render(report)
            put(run/'RESULTS.md',md)
            if dest.is_dir():
                put(dest/'RESULTS.md',md)
                last=report['n']
            print('Published',report['n'],flush=True)
        if done:
            finish()
            break
    except Exception as e:
        print('Retrying',repr(e),flush=True)
    time.sleep(20)

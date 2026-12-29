"""Read a live or completed joint run. Report a Q level only after all its keys exist for that model."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
from experiments.reach_dev.pool.confirm import b200_report as confirm
from experiments.reach_dev.pool.lfcode.b200_report import read
from experiments.reach_dev.pool.m3lf.analyze import acc, rec, grp, equal
from experiments.reach_dev.pool.qampari import joint, plan
from experiments.reach_dev.pool.qampari.questions import plain

NAMES = {**confirm.NAME, 'own':'vị trí tách (oracle)'}
METRICS = ('Acc', 'Recall@8', '#Ans', '#Ans ở cùng số lượt đúng')
B = 20000

def clusters(ids, items):
    """Connected components of questions sharing at least one normalized alias."""
    parent, owner = {}, {}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in ids:
        parent[i] = i
        for g in items[i]['answers']:
            for name in map(plain,g):
                if name:
                    parent[root(i)] = root(owner.setdefault(name,i))
    c = defaultdict(list)
    for j,i in enumerate(ids):
        c[root(i)].append(j)
    return list(c.values())

def paired_ci(x, units=None):
    """Columns share the same resampled questions. Cluster replicates keep question weights."""
    x = np.asarray(x, dtype=float)
    if not len(x):
        raise ValueError('empty comparison')
    if units is None:
        sums, sizes = x, np.ones(len(x))
    else:
        sums = np.asarray([x[u].sum(axis=0) for u in units])
        sizes = np.asarray([len(u) for u in units])
    # Each chunk is a set of bootstrap replicate counts rather than a B x N x metrics tensor.
    rng = np.random.default_rng(0)
    results = []
    for start in range(0,B,500):
        idx = rng.integers(len(sums), size=(min(500,B-start),len(sums)))
        freq = np.zeros(idx.shape,dtype=float)
        np.add.at(freq, (np.arange(len(idx))[:,None],idx), 1)
        results.append((freq @ sums)/(freq @ sizes)[:,None])
    return np.column_stack([x.mean(axis=0), np.percentile(np.concatenate(results), [2.5,97.5],axis=0).T]).tolist()

def compare(rows, ids, arms, pairs, units=None):
    by = {(r['id'], r['arm'], r['seed']):r for r in rows}
    means, delta, paired = {}, {}, []
    for a,seeds in arms.items():
        z = np.array([[[f(by[i,a,s]) for f in (acc,rec,grp)] for s in seeds] for i in ids])
        means[a] = z.mean(axis=(0,1)).tolist()
        delta[a] = z.mean(axis=1)
    for a,b in pairs:
        if arms[a] != arms[b]:
            raise ValueError('Unpaired seeds')
        hits = [np.mean([equal(by[i,a,s],by[i,b,s]) for s in arms[a]]) for i in ids]
        paired.append(np.column_stack((delta[a]-delta[b], hits)))
    ci = paired_ci(np.column_stack(paired), units)
    gaps = {a+'-'+b:dict(zip(METRICS,ci[4*j:4*j+4])) for j,(a,b) in enumerate(pairs)}
    return dict(n=len(ids), means=means, gaps=gaps, clusters=len(units) if units else None)

def emit(text, title, result):
    text.extend(['',f"#### {title} ({result['n']} câu)",'',
                 '| Bản | Acc (%) | Recall@8 (%) | #Ans |','|---|---:|---:|---:|'])
    for a,v in result['means'].items():
        text.append('| '+NAMES[a]+' | '+' | '.join(f'{x:.3f}' for x in v)+' |')
    text.extend(['','| Chênh lệch | Acc (điểm) | Recall@8 (điểm) | #Ans | #Ans cùng số lượt đúng |','|---|---:|---:|---:|---:|'])
    for k,v in result['gaps'].items():
        a,b = k.split('-')
        text.append(f'| {NAMES[a]} − {NAMES[b]} | '+' | '.join(f'{x:+.3f} [{l:.3f}, {h:.3f}]' for x,l,h in v.values())+' |')

def analyze(text, level, rows, items):
    ids = sorted(items)
    results = {}
    def add(tag, title, subset, arms, pairs, usual=False, units=None):
        if not subset:
            results[tag] = {'n':0}
            text.append(f'\n{title} — không có câu đủ điều kiện.')
            return
        typed = [dict(r,groups=r['usual']) for r in rows] if usual else rows
        results[tag] = compare(typed, subset, arms, pairs, units)
        emit(text, title, results[tag])
        return results[tag]

    if level=='Q1':
        arms = {a:(909,) for a in plan.SPEC[plan.SIMPLE][0][0]}
        pairs = [('openfirst',a) for a in arms if a!='openfirst']
        main = add('exact','Khớp tên theo QAMPARI',ids,arms,pairs)
        gaps = main['gaps']
        lo = gaps['openfirst-det_post']['Acc'][1]
        det = main['means']['det_post'][0]
        ratio = results['lower_vs_det_pct'] = 100*lo/det if det else None
        tests = results['tests'] = {
            'H-Q1-1':all(gaps['openfirst-'+a]['Recall@8'][1]>0 for a in ('det_post','daedal','tlc_off32')),
            'H-Q1-2':lo>=-3,
            'H-Q1-3':gaps['openfirst-egi_paper']['Acc'][1]>0}
        text.extend(['',*(f'- {k} {confirm.Tables.verdict(v)}' for k,v in tests.items())])
        text.append('- Cận dưới so với Acc của Det ' + (f'{ratio:.2f}%.' if det else 'không xác định vì Det bằng 0.'))
        if ratio is None or ratio < -15 or not tests['H-Q1-2']:
            text.append('- Không kết luận giữ nguyên độ chính xác.')
        for source in sorted({r['kind'] for r in items.values()}):
            add(source,source,[i for i in ids if items[i]['kind']==source],arms,pairs)
        any_hit = sorted({r['id'] for r in rows if grp(r)})
        add('any_hit','Ít nhất một lượt đúng trong năm bản, chỉ mô tả',any_hit,arms,pairs)
        add('usual','Đối chiếu bằng bộ chấm CoverageQA',ids,arms,pairs,True)
    else:
        positions = {}
        for r in rows:
            b = min(((-n,int(k)) for k,n in r['parting'].items()))[1]
            if positions.setdefault(r['id'],b)!=b or (b==1)!=(r['id'] in joint.FIRST):
                raise ValueError('Token positions disagree for '+r['id'])
        late = [i for i in ids if 2<=positions[i]<=16]
        results['positions'] = dict(sorted(Counter(positions.values()).items()))
        text.append(f"\nPhân bố vị trí {results['positions']}. Có {len(late)}/{len(ids)} câu ở vị trí 2–16.")
        arms = {a:(909,1010) for a in ('lead','hot0','own')}
        pairs = [('own','hot0'),('own','lead'),('hot0','lead')]
        main = add('exact','Vị trí 2–16, khớp tên theo QAMPARI',late,arms,pairs)
        if main:
            tests = results['tests'] = {h:main['gaps'][k]['#Ans'][1]>0 for h,k in [('H-Q2a','own-hot0'),('H-Q2b','own-lead')]}
            text.extend(['',*(f'- {k} {confirm.Tables.verdict(v)}' for k,v in tests.items())])
            units = clusters(late,items)
            add('cluster',f'Bootstrap theo {len(units)} cụm chung tên đáp án',late,arms,pairs,units=units)
            for part in ('dev','test'):
                add(part,'Riêng '+part,[i for i in late if items[i]['part']==part],arms,pairs)
            add('usual','Đối chiếu bằng bộ chấm CoverageQA',late,arms,pairs,True)
            results['prefix_pct'] = {}
            text.append('\nTỷ lệ khớp tiền tố tham chiếu trước vị trí tách, trên tất cả bản nháp của các câu đủ điều kiện.')
            for a in [*arms,'openfirst','det_post']:
                flags = [hit for r in rows if r['id'] in late and r['arm']==a for hit in r['prefix_hits']]
                pct = results['prefix_pct'][a] = 100*float(np.mean(flags))
                text.append(f'- {NAMES[a]} {pct:.2f}% ({sum(flags)}/{len(flags)})')
        both = {a:(909,) for a in ('openfirst','det_post')}
        add('decoder_all','OpenFirst so với Det trên toàn bộ shared',ids,both,[('openfirst','det_post')])
        add('decoder_late','OpenFirst so với Det ở vị trí 2–16',late,both,[('openfirst','det_post')])
    return results

def report_qampari(index, logical, sources):
    text = ['# QAMPARI · Một đáp án mỗi lượt', '',
            'Tám lượt mỗi ô. Khoảng 95% từ 20.000 lần bootstrap theo câu sau khi lấy trung bình các seed trong câu. Phần theo cụm giữ các câu chung tên đáp án cùng nhau. Các tập Q1 và Q2 có 34 câu chung. Không cộng hai tập như hai mẫu độc lập.']
    info = {}
    for level,data in [('Q2',plan.SHARED),('Q1',plan.SIMPLE)]:
        items = {r['id']:r for r in plan.questions(data)}
        text.extend(['',f'## {level} · {len(items)} câu'])
        info[level] = {}
        for model in plan.base.TWO:
            keys = [k for k in logical[level] if k[0]==model]
            count = sum(sources[k] in index for k in keys)
            text.extend(['',f'### {confirm.MODEL[model]} · {count}/{len(keys)} ô theo kế hoạch'])
            result = info[level][model] = dict(have=count,need=len(keys))
            if count!=len(keys):
                text.append('\nChờ đủ ô của mô hình này trước khi chấm.')
                continue
            rows = [dict(index[sources[k]],data=k[1],arm=k[2]) for k in keys]
            result.update(analyze(text,level,rows,items))
    return '\n'.join(text)+'\n',info

def main(out):
    out = Path(out)
    logical,sources,physical = joint.prepare()
    rows = read(out/'cells.jsonl') if (out/'cells.jsonl').exists() else read(out/'cells_slim.jsonl.gz')
    index = {joint.key(r):r for r in rows}
    expected = set(sources.values())
    if len(index)!=len(rows) or set(index)-expected:
        raise ValueError('Unexpected or duplicate cell in joint run')
    for k,r in index.items():
        if len(r['groups'])!=8 or len(r['texts'])!=8 or not r['gold_count']:
            raise ValueError(f'Invalid cell {k}')
        if k[1] in (plan.SIMPLE,plan.SHARED) and len(r['usual'])!=8:
            raise ValueError(f'Incomplete QAMPARI score {k}')
        if k[1]==plan.SHARED and len(r['prefix_hits'])!=8:
            raise ValueError(f'Incomplete QAMPARI prefix {k}')
    timing = read(out/'timing.jsonl')
    expected_clock = joint.timing_keys()
    clock = {joint.key(r) for r in timing}
    if len(clock)!=len(timing) or clock-expected_clock:
        raise ValueError('Unexpected timing cells')
    old = Path(confirm.__file__).with_name('old_cells.jsonl.gz')
    covrows = [r for r in rows if r['data'] in (confirm.COV,confirm.SENT)]
    T = confirm.Tables(covrows,read(old),{},timing)
    ctext = T.write()
    qtext,qdata = report_qampari(index,logical,sources)
    reuse = [{'target':k,'source':v} for k,v in sources.items() if k!=v]
    levels = {k:{'have':sum(j in index for j in keys),'need':len(keys)} for k,keys in physical.items()}
    complete = set(index)==expected and clock==expected_clock
    status = dict(complete=complete,have=len(index),need=len(expected),levels=levels,
                  timing=len(clock),timing_need=len(expected_clock),missing=sorted(expected-set(index)),
                  missing_timing=sorted(expected_clock-clock))
    summary = ('# OpenFirst · '+('ĐÃ ĐỦ' if complete else 'CHƯA ĐỦ')+
               f'\n\n{len(index)}/{len(expected)} ô riêng biệt, {len(clock)}/{len(expected_clock)} ô đo giờ. '
               'Bảng QAMPARI dùng lại 148 ô trùng theo reuse.json.\n\n'+
               '\n'.join(f"- {k} {v['have']}/{v['need']}" for k,v in levels.items())+'\n')
    files = {'BANG_MAIN.md':summary+'\n'+ctext+'\n'+qtext,'BANG_XAC_NHAN.md':ctext,'BANG_QAMPARI.md':qtext,
             'xac_nhan.json':T.data,'qampari.json':qdata,'status.json':status,'reuse.json':reuse}
    for name,value in files.items():
        tmp = out/(name+'.tmp')
        tmp.write_text(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,indent=1,allow_nan=False))
        tmp.replace(out/name)
    with gzip.open(out/'cells.gz.tmp','wt') as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (out/'cells.gz.tmp').replace(out/'cells_slim.jsonl.gz')
    dest = out/(out.resolve().name+'.tar.gz')
    tmp = dest.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as archive:
        for path in [*(out/name for name in (*files,'cells_slim.jsonl.gz','timing.jsonl','check.jsonl','failed.json')),
                     Path('SHA256SUMS'),Path('main.log'),Path(plan.FILE).with_name('PREREG_QAMPARI.md'),
                     old.with_name('PREREG_CONFIRM.md'),Path('HUONG_DAN.md')]:
            if path.is_file():
                archive.add(path,arcname=path.name)
    tmp.replace(dest)
    print(summary)

if __name__=='__main__':
    main(sys.argv[1])

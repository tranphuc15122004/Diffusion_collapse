"""Render the paired RCD v2 DEV analysis in Vietnamese without changing its gates."""
import json
import sys
from pathlib import Path
from statistics import mean

dev = Path(sys.argv[1])
payload = json.loads((dev / 'rcd_v2_dev_summary.json').read_text())
c = payload['completeness']
if c['main_invalid'] or not payload['zero_test_leakage']['clean_zero_leakage'] or c['any_uncertified_steps']:
    raise ValueError('Audit failed. Inspect the analysis JSON.')
arms = payload['arm_summaries']
pairs = payload['contrasts_v2_minus_ref']
decision = payload['decisions']['A']['by_model']
models = {'dream':'Dream 7B','llada':'LLaDA 8B'}
names = {'rcd_v2':'RCD v2','b2_m3_rac318':'M3','b0_det':'Det','a2_cp15_risk18':'P','q_ctrl_v2':'Q-ctrl','rcd05':'RCD-05','egi':'EGI','tlc10':'TLC10','b1_pl15':'PL15'}
lines = []
def say(*text):
    lines.extend([*text,''])
def table(headers,rows):
    lines.append('| '+' | '.join(headers)+' |')
    lines.append('|---|'+'---:|'*(len(headers)-1))
    for r in rows:
        assert len(r)==len(headers)
        lines.append('| '+' | '.join(map(str,r))+' |')
    lines.append('')
def ci(x,key,scale=1):
    a,b=x[key+'_ci95']
    return f"{x[key+'_mean']*scale:+.4f} [{a*scale:+.4f}, {b*scale:+.4f}]"
def num(s,k,scale=1):
    return f"{s[k]['mean']*scale:.4f}" if s.get('complete') else '—'
def yes(x):
    return 'Đạt' if x else 'Trượt'
def complete(f):
    return [a for a in names if arms[f].get(a,{}).get('infchat',{}).get('complete')]
nr=c['main_valid']
assert nr in (84,88)
n_gen=sum(len(json.loads(l)['predictions']) for p in (dev/'rollout').glob('*/predictions.jsonl') for l in p.read_text().splitlines() if l.strip())
say('# RCD v2 · Đánh giá Phase II trên DEV',f"**{nr}/88 tác vụ chính · {n_gen:,} lượt sinh · 2 mô hình · 2 seed · K = 8**")
if 'mixed_hardware_qctrl_s202_l4_batch2' in payload['diagnostic_reasons']:
    say('**Q-Control seed 202 dùng L4 và batch 2.** Các đối chiếu gộp Q-Control chỉ mang tính bổ sung vì khác thiết bị, cách chia batch và chuỗi RNG.')
say('## CONFIRMED · Phạm vi đã xác minh',f"Kiểm tra cấu hình và dữ liệu xác nhận {nr} tác vụ hợp lệ. Không phát hiện prompt thuộc tập niêm phong hoặc bước RCD v2 chưa được chứng nhận. Hiệu chỉnh F0 trên bốn tổ hợp mô hình và tác vụ đã được kiểm tra. Chưa có kết quả xác nhận độc lập về ưu thế của RCD v2.")
say('## EXPLORATORY · Kết quả trên DEV','Mỗi mô hình dùng cùng 30 prompt CoverageQA, 30 Infinity Chat và 24 câu ngắn. Mỗi prompt có 8 lượt sinh cho mỗi seed 101 và 202. Lấy trung bình hai seed trong prompt rồi so sánh ghép cặp. Khoảng tin cậy 95% dùng 5.000 mẫu bootstrap. Kiểm định đổi dấu hai phía dùng 10.000 lần và seed thống kê 42. Các khoảng riêng lẻ chưa điều chỉnh đa kiểm định.')
say('### A · Có thay được M3 không?','A1 đòi SVP và Distinct-K tăng so với Det. A2 đòi SVP tăng so với M3 sau hiệu chỉnh Holm trên hai mô hình. A3 đòi Recall@8 tăng so với Det và cận dưới 95% của chênh lệch Accuracy ≥ −3 điểm phần trăm. A4 yêu cầu Compliance bộ ngắn ≥ 85% và Rep4 < 2% riêng trên từng bộ Infinity Chat và câu ngắn.')
table(['Mô hình','A1','ΔSVP so M3 [95%]','p Holm','A2','A3','A4'],[
    [models[f],yes(a['a1_inf_vs_det_pass']),ci(pairs['infchat'][f]['b2_m3_rac318'],'delta_svp'),f"{a['inf_p_svp_vs_m3_holm']:.4f}",yes(a['inf_p_svp_vs_m3_holm']<.05 and a['inf_delta_svp_vs_m3']>0),yes(a['a3_cov_vs_det_pass']),yes(a['a4_quality_pass'])] for f,a in decision.items()])
say('SVP là trung bình theo prompt của tỷ lệ cặp hợp lệ nhân khoảng cách cosine trung bình trong cặp hợp lệ. Nếu không có cặp hợp lệ, SVP bằng 0. Distinct-K đếm cụm câu hợp lệ bằng BGE-M3, ngưỡng cosine 0,85 và phân cụm tham lam. Recall@8 tính tỷ lệ nhóm đáp án chuẩn được tìm thấy rồi lấy trung bình theo câu. Accuracy tính tỷ lệ lượt trả lời đúng. Dấu — chỉ phần không có đủ dữ liệu.')
for f,label in models.items():
    say('### '+label)
    rows=[]
    for k in complete(f):
        t=arms[f][k]
        i,q,s=t['infchat'],t['covqa'],t['short24']
        rows.append([names[k],num(i,'svp'),num(i,'p_both_valid'),num(i,'distinct_k_greedy'),num(q,'recall',100),num(q,'acc',100),num(s,'compliance',100),num(i,'rep4',100),num(s,'rep4',100)])
    table(['Chính sách','SVP','P(cặp hợp lệ)','Distinct-K','Recall %','Acc %','Tuân thủ %','Rep4 chat %','Rep4 ngắn %'],rows)
    say('Chênh lệch lấy RCD v2 trừ đối chứng. Recall và Accuracy dùng điểm phần trăm. Kết luận không thua kém Accuracy chỉ áp dụng cho biên −3 điểm.')
    rows=[]
    for k in complete(f)[1:]:
        i,q=pairs['infchat'][f][k],pairs['covqa'][f][k]
        rows.append([names[k],ci(i,'delta_svp'),ci(q,'delta_recall',100),ci(q,'delta_acc',100),yes(q['ni_pass_ci'])])
    table(['Đối chứng','ΔSVP [95%]','ΔRecall [95%]','ΔAcc [95%]','Biên Acc'],rows)
say('### B · Đa dạng và cơ chế','P là CP15 + Risk18. Q-ctrl là đối chứng hiệu chỉnh theo từng mô hình và tác vụ. ΔU đo thay đổi số nhóm đúng kỳ vọng khi hai nhánh có cùng số lượt đúng. ΔD đo thay đổi khoảng cách giữa các câu hợp lệ trên phần dữ liệu chung. Ba thành phần tiếp theo phân rã ΔSVP thành tỷ lệ cặp hợp lệ, khoảng cách và phần ngoài hỗ trợ chung.')
rows=[]
for f in models:
    for k in ('a2_cp15_risk18','q_ctrl_v2','b2_m3_rac318'):
        if k not in complete(f): continue
        i,q=pairs['infchat'][f][k],pairs['covqa'][f][k]
        rows.append([f+' / '+names[k],ci(q,'delta_equal_hit'),ci(i,'delta_cond_dissim_common'),str(i['n_prompt_seeds_common'])+'/60',*[f"{i['svp_decomp_'+x]:+.5f}" for x in ('yield','dissim','outside_support')]])
table(['So với','ΔU [95%]','ΔD [95%]','Cặp prompt–seed','Tỷ lệ','Khoảng cách','Ngoài'],rows)
say('### C · So sánh với các phương pháp khác','Xếp hạng dưới đây dựa trên ước lượng điểm trong từng tác vụ. Không suy ra ưu thế thống kê từ thứ hạng. SVP xét EGI, TLC10, PL15, RCD-05 và RCD v2. Recall@8 xét thêm M3.')
for f in models:
    for ds,key in [('infchat','svp'),('covqa','recall')]:
        group=['rcd_v2','egi','tlc10','b1_pl15','rcd05']+(['b2_m3_rac318'] if ds=='covqa' else [])
        values={k:arms[f][k][ds][key]['mean'] for k in group}
        say(f"**{models[f]} · {key}** — "+' · '.join(f"{names[k]} {values[k]:.5f}" for k in sorted(group,key=values.get,reverse=True)))
say('### Chi phí và tần suất can thiệp','RCD v2 chỉ cho phép một lần thay đổi phân phối chọn vị trí trong phần đầu quỹ đạo. TV đo mức thay đổi phân phối so với P. Tỷ lệ bật cao không tự chứng minh cải thiện đầu ra. Thời gian dưới đây là trung bình mỗi seed, lấy run_sec, không tính nạp mô hình. So sánh thời gian chỉ mô tả lần chạy A100 này.')
rows=[]
for f in models:
    for ds in ('covqa','infchat','short24'):
        def read(arm,file):
            return [json.loads((dev/'rollout'/f'{f}_{ds}_{arm}_s{s}'/file).read_text()) for s in (101,202)]
        v=read('rcd_v2','run_meta.json')
        m=read('b2_m3_rac318','run_meta.json')
        ts=read('rcd_v2','stage2_telemetry.json')
        run=mean(t['run_sec'] for t in v)
        base=mean(t['run_sec'] for t in m)
        rows.append([f+' / '+ds,f"{100*mean(t['rcd_v2_traj_activation_rate'] for t in ts):.1f}%",f"{mean(t['rcd_v2_active_mean_tv_vs_p'] for t in ts):.4f}",f"{mean(t['rcd_v2_mean_tv_vs_p'] for t in ts):.5f}",f"{mean(t['mean_nfe'] for t in v):.0f}",f"{max(t['peak_vram_gb'] for t in v):.1f}",f"{run:.1f}",f"{base:.1f}",f"{100*(run/base-1):+.1f}%"])
table(['Mô hình / tập','Bật','TV khi bật','TV mọi bước','NFE','GB đỉnh','v2 (s)','M3 (s)','Δ thời gian'],rows)
say('### CoverageQA theo số nhóm đáp án chuẩn','So sánh với P ở cùng số lượt đúng. Các tầng có ít prompt chỉ dùng để đặt giả thuyết.')
rows=[]
for f in models:
    for ref in ('a2_cp15_risk18','q_ctrl_v2'):
        if ref not in complete(f): continue
        for b,d in pairs['covqa'][f][ref]['by_gold_support'].items():
            rows.append([f,names[ref],{'narrow_le5':'≤5','medium_6_15':'6–15','wide_gt15':'>15'}[b],d['n_prompts'],f"{d['delta_equal_hit_mean']:+.4f}",f"{100*d['delta_recall_mean']:+.2f}",f"{100*d['delta_acc_mean']:+.2f}"])
table(['Mô hình','Đối chứng','Số nhóm','n','ΔU','ΔRecall (điểm)','ΔAcc (điểm)'],rows)
say('## FAILED / INCOMPLETE · Tiêu chí chưa đạt','Cả hai mô hình đều trượt A3. So với Det, cận dưới 95% của ΔAccuracy là −5,00 điểm trên Dream và −6,25 điểm trên LLaDA. Các khoảng đều chứa 0. Dữ liệu chưa loại trừ thiệt hại vượt biên 3 điểm, cũng chưa chứng minh Accuracy giảm. Thêm Q-ctrl không thay đổi phép so sánh này.')
if nr<88:
    say('Bốn ô Q-ctrl seed 202 chưa có trong bản sao này. Đã loại riêng đối chứng này khỏi các bảng hai seed. Tài khoản Colab trước đã hết CU. Không điền 0 vào ô còn thiếu.')
say('## HIGHEST VERIFIED RUNG · R5, đánh giá thử trên DEV',f"Trạng thái của trình chấm là **{payload['process_status']}**. Đã có đủ hai seed cho các so sánh với Det và M3. Dữ liệu này không phải tập xác nhận độc lập. Phiên bản RCD v2 có mã cấu hình `{payload['rcd_v2_config_hash']}`.")
say('## EVIDENCE GAPS · Bằng chứng còn thiếu','Thiếu F2 ghép cặp seed 303 nên chưa thể hoàn tất họ 10 kiểm định B về cơ chế. Chưa có 48 ablation về tín hiệu, thời điểm và tương tác với STOP. Không suy ra tác dụng nhân quả của từng thành phần từ tỷ lệ bật hoặc ΔSVP. Không mở tập test đã niêm phong.')
say('## RECOMMENDED NEXT · Quyết định','**Giữ M3 RAC(3,18) làm phương pháp chính.** Ưu tiên kiểm tra trên DEV xem lợi ích về nhóm đáp án còn giữ được khi hạn chế thay đổi ở các câu dễ mất lượt đúng. So sánh ghép cặp với P và M3, giữ nguyên K, lịch bước, seed và biên Accuracy. Chỉ cân nhắc khóa ứng viên mới khi đạt tiêu chí trên cả hai mô hình. Chưa có cơ sở chi thêm cho toàn bộ ablation của cấu hình này.')
say('### Tài liệu đối chiếu','Quy tắc A/B/C lấy từ `docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md`. Chi tiết phương pháp và kế hoạch nằm ở tài liệu 05 và 06 cùng thư mục. Chỉ số gốc và khoảng tin cậy lưu trong `rcd_v2_dev_summary.json`. Bảng chi tiết tiếng Anh nằm trong `RCD_V2_DEV_REPORT.md`.')
(dev/'RCD_V2_BAO_CAO.md').write_text('\n'.join(lines),encoding='utf-8')

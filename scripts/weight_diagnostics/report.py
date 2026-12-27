"""Generate explanations and tables from this run, without copying pilot conclusions."""
import json
from pathlib import Path
from settings import settings


def fmt(value):
    if value is None: return 'undefined'
    if isinstance(value,float): return f'{value:.8g}'
    return str(value).replace('|','\\|')


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(fmt(v) for v in row)+' |' for row in rows])


def main():
    cfg=settings();root=Path(cfg['output'])
    checkpoint=json.loads((root/'checkpoint.json').read_text())
    groups=checkpoint['groups'];ranks=checkpoint['gauge_ranks']
    blocks=[]
    def add(text): blocks.append(text)
    add(f"# Weight diagnostics: {cfg['label']}")
    add('Báo cáo được sinh từ run này. Checkpoint paths, SHA-256, source hashes và runtime nằm trong checkpoint.json; cấu hình nằm trong run_config.json. Không lấy kết luận số học của lần pilot làm kết luận cho checkpoint mới.')
    add(table(['Checkpoint','SHA-256'],[(role,checkpoint[role]['sha256']) for role in ('initial','finetuned')]))
    add('## 1. Scale và số tham số')
    add('Raw=sum(abs(delta W)); mean=raw/N; relative=raw/L1(W_initial). Mean chỉ bỏ cardinality, không chuẩn hóa scale trọng số. Với N bằng nhau, raw/mean có cùng ranking. Scale=mean(abs(W_initial)); P95/P05 là tỷ số phân vị, không phải CI. Spearman đo tương quan thứ hạng, không đo tỷ lệ nguyên nhân.')
    add(table(['Family','Units','Parameter counts','Initial scale P95/P05','Raw/scale rho'],
        [(f,g['units'],g['parameter_counts'],g['initial_mean_abs']['p95_over_p05'],g['rho_raw_initial_scale']) for f,g in groups.items()]))
    add('Giới hạn kết luận: scale/count khác nhau không tự chứng minh ranking kém. So trong family và layer; head lớn hơn FFN không tự quan trọng hơn.')
    add('## 2. Độ nhạy ranking với chuẩn hóa và membership')
    add(table(['Family','Top10 raw/mean','Top10 raw/relative','Bottom10 raw/relative','Top10 full/incoming-only'],
        [(f,g['top10_overlap_raw_mean'],g['top10_overlap_raw_relative'],g['bottom10_overlap_raw_relative'],g['top10_overlap_raw_incoming']) for f,g in groups.items()]))
    add('Overlap là phần giao chia kích thước tập chọn, không phải accuracy. Chọn ceil(10% số unit), gộp các layer trong từng family. Incoming-only=head Q rows+bias hoặc FFN fc1 rows+bias. Membership đầy đủ: '+json.dumps(checkpoint['policy'],ensure_ascii=False))
    add('## 3. Đổi scale nhưng giữ nguyên contribution của head')
    add(f"Ở CẢ initial và finetuned, đặt V'=cV, bV'=c*bV, O'=O/c với c={cfg['gauge_scale']}. Q/K không đổi: A(XV+bV)O giữ nguyên. Ví dụ scalar: V/O ban đầu 1/2, finetuned 1.1/2.2 có raw=0.3. Đổi c=10 cho cả hai endpoint giữ output 2x và 2.42x nhưng raw=1.02. Không train thêm.")
    add('Policy: chọn head raw thấp nhất mỗi layer trước biến đổi. Rank 1=raw thấp nhất, 16=cao nhất; đây là thứ hạng raw, không phải oracle importance.')
    add(table(['Layer index','Selected head','Rank before','Rank after','Score before','Score after','Factor'],
        [(r['layer'],r['selected_head'],r['rank_before'],r['rank_after'],r['score_before'],r['score_after'],r['factor']) for r in ranks]))
    error=max(r['relative_max_error'] for r in checkpoint['gauge_numeric'])
    add(f'Numeric control: fixed synthetic attention, real weights, FP64 head 0 ở layers 0/12/23, max relative error={error:.6g}. Đây là numeric local contribution check, không phải audio/EER full-model test. Invariance kiểm tra sự phụ thuộc biểu diễn; chưa chứng minh scale tự nhiên gây giảm EER hay normalized score tốt hơn.')
    if checkpoint['reference_comparison']:
        add('### So với checkpoint trước')
        add(table(['Family','Raw rank rho','Top10 overlap','Bottom10 overlap'],
            [(f,r['rho_raw'],r['top10_overlap'],r['bottom10_overlap']) for f,r in checkpoint['reference_comparison'].items()]))
    summary_path=root/'audio/summary.json'
    if summary_path.exists():
        summary=json.loads(summary_path.read_text());rows=summary['rows']
        verification=json.loads((root/'audio/verification.json').read_text())
        add('## 4. Bỏ riêng từng unit: đo ảnh hưởng thực tế')
        add('48 calibration và 96 evaluation, speaker/ID không trùng; cố định manifest. Dev đã dùng chọn checkpoint nên pilot không phải test hoàn toàn độc lập. Eval mode, không RawBoost, 64600 samples/16 kHz. Chỉ block 24; không suy ra toàn 24 block hoặc conv. Gate Taylor=E(abs(d loss/d z)); empirical Fisher proxy=0.5 E((d loss/d z)^2) với label thật; energy FFN=E(a_j^2)*L2(W2_column)^2. Hai score gradient có thêm chi phí label/audio calibration.')
        add('Oracle cục bộ: H=E(abs(loss_after-loss_baseline)) đo ảnh hưởng KHÔNG XÉT DẤU; delta CE=E(loss_after-loss_baseline) dương nghĩa gây hại, âm nghĩa cải thiện. Ảnh hưởng lớn không đồng nghĩa unit có ích. Score tốt để bảo toàn hàm nên tương quan dương với H; score tối ưu CE cần xem cả delta có dấu.')
        correlations=summary['single_unit_correlations']
        add(table(['Score','16 head rho vs H','24 sampled FFN rho vs H'],
            [(m,correlations['head'].get(m,{}).get('rho_abs_loss'),correlations['ffn'].get(m,{}).get('rho_abs_loss')) for m in ('raw','relative','taylor','fisher','energy')]))
        add('## 5. Cùng ngân sách cắt: CE và EER')
        add(f"Baseline CE={summary['baseline_ce_float64']:.10g}; EER={summary['baseline_eer_percent']:.6g}%. CE thấp hơn tốt hơn. Đây là balanced CE, không phải weighted dev loss training. Budget là phần unit của block cuối, KHÔNG phải sparsity toàn model. Cùng family/k thì chi phí tham số bị vô hiệu hóa bằng nhau; chưa physical export, chưa đo latency hoặc recovery/KD.")
        add('CI là paired percentile bootstrap theo 10 speaker, 5000 draws; chưa hiệu chỉnh multiple comparisons. Khoảng CE(method)-CE(raw) hoàn toàn âm ủng hộ method trên sample pilot; hoàn toàn dương ủng hộ raw; qua 0 chưa phân biệt được. EER dùng bona-fide logit theo upstream; 48/48 audio cho độ phân giải thô.')
        add(table(['Family','k','Method','CE','EER %','CE - raw','95% paired cluster interval','Pilot reading'],[
            (r['family'],r['k'],r['method'],r['ce'],r['eer_percent'],r['ce_minus_raw'],r['ce_minus_raw_ci95'],
             'same baseline' if r['method']=='raw' else 'favors method' if r['ce_minus_raw_ci95'][1]<0 else 'favors raw' if r['ce_minus_raw_ci95'][0]>0 else 'unresolved')
            for r in rows if r['kind']=='budget']))
        add('Negative control: cắt raw CAO thay vì raw thấp, tại cùng k.')
        add(table(['Family','k','CE raw low','CE raw high'],[
            (family,k,next(r['ce'] for r in rows if r['name']==f'{family}_raw_{k}'),next(r['ce'] for r in rows if r['name']==f'{family}_raw_high_{k}'))
            for family,k in [('head',2),('ffn',409)]]))
        add('![Ablation curves](audio/experiments.png)')
        add('## 6. Rollback không đồng nghĩa bỏ unit')
        add('12 neuron được cố định trước; rollback fc1 row+bias+fc2 column về pretrained. Không rollback upstream/backend. So với zero contribution để tách adaptation khỏi current utility. Hiệu ứng rất nhỏ phải được đọc cùng numerical floor, không tự suy thành bằng chứng task utility.')
        add(table(['FFN unit','H zero','H rollback','Delta CE zero','Delta CE rollback'],
            [(r['unit'],r['zero_abs_delta_loss'],r['rollback_abs_delta_loss'],r['zero_signed_delta_loss'],r['rollback_signed_delta_loss']) for r in summary['rollback_comparison']]))
        add('## 7. Movement có đang phản ánh shrinkage?')
        direction=json.loads((root/'audio/direction.json').read_text())
        add('r=L1(W_ft)/L1(W_init); q=max(0,L1(W_init)-L1(W_ft))/raw. q gần 1 nghĩa gần toàn bộ L1 movement được phản ánh bằng giảm norm RÒNG; không phải tỷ lệ gradient do weight decay. Cosine(delta,W_init) âm thể hiện xu hướng ngược hướng trọng số ban đầu. Không đủ quy nguyên nhân cho optimizer nếu chưa có đối chứng.')
        add(table(['Family','Median r','Median q','Median cosine','Raw/ratio rho'],
            [(f,g['current_to_initial_norm_ratio']['median'],g['net_shrink_fraction_of_movement']['median'],g['cosine_delta_initial']['median'],g['rho_raw_norm_ratio']) for f,g in direction.items()]))
        f=direction['ffn']
        add(f"FFN top10 raw median energy={f['top10_raw_median_energy']:.8g}; bottom10={f['bottom10_raw_median_energy']:.8g}; raw/energy rho={f['rho_raw_energy']:.6g}. So contribution HIỆN TẠI giữa hai nhóm; không phải đo energy thay đổi qua training.")
        add('![Shrinkage](audio/shrinkage.png)')
        add('## Kiểm tra kỹ thuật')
        add('Source/model/audio SHA và IDs có trong JSON. Cache fingerprint gồm checkpoint, initial, audio bytes, sample manifest và trainer code; không dùng cache checkpoint cũ cho checkpoint mới.')
        add('```json\n'+json.dumps(verification,ensure_ascii=False,indent=2)+'\n```')
    else:
        add('## 4–7. Audio/rollback/shrinkage chưa chạy')
        add('Run này chỉ đo checkpoint và phép thử bất biến. Dùng --audio với trainer/audio root để chạy pilot cố định. Không suy ra loss/EER từ thống kê weights.')
    add('## Đánh giá và phương pháp thay thế')
    add('Tách ba mức kết luận: (1) phụ thuộc count/scale/biểu diễn; (2) dự báo can thiệp ở block cuối; (3) EER toàn pipeline joint KD/recovery. Chỉ kết luận đúng mức thực sự đã đo. Overlap thấp không xác nhận phương pháp tốt; H cao không đồng nghĩa utility tốt; CE tốt hơn trên pilot không chứng minh official EER/OOD tốt hơn.')
    add(table(['Candidate','Addresses','Still needs validation'],[
        ('Mean movement','Cardinality','Same ranking as raw within fixed-size head/FFN groups'),
        ('Relative movement','Initial total scale','Not invariant to all within-unit gauges; denominator floor; compare actual ablation'),
        ('Gate Taylor','Current task sensitivity','Calibration-domain dependence; local approximation; interactions'),
        ('Empirical Fisher gate','Squared sensitivity','Proxy, not exact Hessian; outlier sensitivity'),
        ('Contribution energy','Current contribution without labels','Not task utility; still requires audio'),
        ('Residual movement after fitted shrink factor','Remove uniform norm contraction','New untested hypothesis; not general gauge invariance'),
        ('Hybrid prior','Adaptation + sensitivity','Untested mixture; match lambda calibration, budget and data')]))
    add('Quy trình kết luận: kiểm tra head và FFN riêng, toàn bộ budgets và random seeds; báo cả phản ví dụ không thuận hypothesis. Chọn ứng viên bằng calibration, xác nhận trên evaluation mới/OOD, rồi giữ KD/data/schedule/Params/FLOPs/multiple seeds cố định và chỉ thay prior. Calibrate lambda theo cùng chính sách để tách chất lượng score khỏi độ mạnh regularization.')
    add('Tham khảo: [Task-Aware Eq.2](https://arxiv.org/html/2610.05264v2#S3.SS2), [Taylor](https://arxiv.org/abs/1906.10771), [Fisher](https://arxiv.org/abs/1801.05787). Gate-score variants của pilot được nêu rõ, không gọi đây là tái hiện nguyên xi các thuật toán nguồn.')
    (root/'REPORT.md').write_text('\n\n'.join(blocks)+'\n')
    print(root/'REPORT.md')


if __name__=='__main__': main()

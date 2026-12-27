# Task-Aware Spoof Research

Code nghiên cứu nén **XLS-R 300M + AASIST** bằng distillation và structured pruning có movement prior. README này mô tả phần đã triển khai, thứ tự chạy và các điểm còn cần hoàn thiện.

**Trạng thái:** chưa chạy fine-tune bước 1 chính thức, chưa train pruning/distillation 50k + 25k steps và chưa có kết quả benchmark khoa học. Đã kiểm thử kỹ thuật bằng audio giả, model nhỏ và một số phép kiểm tra với XLS-R đầy đủ. Checkpoint từ smoke test một optimizer update không phải teacher đã fine-tune chính thức.

## 1. Pipeline tổng thể

```text
XLS-R 300M pretrained + AASIST
    |
    | Step 1: supervised fine-tune dense detector trên ASVspoof2019 LA train
    |         validation trên LA dev
    v
Task-finetuned teacher SSL + AASIST backend
    |
    | So sánh SSL weights trước/sau step 1 -> movement scores
    | Chọn epsilon -> calibrate một hệ số movement cố định
    v
Step 2A: joint structured pruning + KD, 50k optimizer steps
    |    target sparsity tăng tuyến tính trong 5k steps đầu
    v
Step 2B: physical pruning / export student nhỏ hơn
    v
Step 2C: further distillation, 25k optimizer steps, KD-only
    v
Step 3: fine-tune frontend đã cắt cùng AASIST trên LA train/dev
    v
Score detector -> EER
```

Step 1 hiện dùng trainer upstream; orchestration và xuất teacher/backend cho package chưa được đóng gói. Các bước sau có APIs/CLI, nhưng cần cấu hình, checkpoint và dữ liệu phù hợp; chưa có lệnh chạy toàn bộ pipeline từ đầu đến cuối.

## 2. Repo có những gì?

| Thành phần | Vị trí | Phạm vi hiện tại |
|---|---|---|
| Kiểm tra source/checkpoint provenance | `src/task_aware/audit.py`, `sources.py`, `configs/sources.lock.json`, `checkpoints.json` | Pin upstream revision/hash và kiểm tra local checkout |
| Chuyển SSL checkpoint | `src/task_aware/conversion.py` | API TorchAudio → DPHuBERT, kiểm tra parity và reload; chưa có conversion CLI riêng |
| Fine-tune dense bước 1 | Upstream `SSL_Anti-spoofing/main_SSL_LA.py` | Chưa có entrypoint/config step 1 trong package |
| Movement score | `src/task_aware/movement.py` | Sum-L1 từ checkpoint pair và manifest vùng tensor |
| Movement prior + KD | `src/task_aware/distillation.py` | Inverse-movement penalty và feature KD tại layer 5/14/24 |
| Chọn scale movement loss | `src/task_aware/calibration.py` | Đo gradient, đề xuất hệ số cố định, không training |
| Joint/further training | `src/task_aware/training.py` | CLI/config, optimizer, checkpoint và export |
| Physical pruning | `src/task_aware/export.py` | Cắt tensor theo upstream, strict reload và kiểm tra drift |
| Detector recovery/scoring | `src/task_aware/detector.py` | Ghép frontend đã cắt với AASIST gốc, fine-tune và ghi scores |
| EER | `src/task_aware/evaluation.py` | Dùng hàm upstream LA/DF, kiểm tra coverage/provenance |
| Dataset adapter | `src/task_aware/data.py` | Original loader/RawBoost → batch KD hoặc labeled detector batch |
| Lifecycle helpers | `src/task_aware/lifecycle.py` | API handoff/save/restore; khác Lightning native checkpoints |
| Kiểm tra cơ bản | `tests/`, `Makefile` | 10 stdlib tests, config audit, tracked-file policy |

Hai upstream khác nhau được dùng cho hai vai trò:

- **SSL_Anti-spoofing:** XLSR-AASIST, original audio loader, protocol, padding, RawBoost, detector scoring và EER.
- **DPHuBERT:** SSL student, HardConcrete gates, DistillModule, optimizer/scheduler và physical pruning.

Source upstream được checkout **ngoài repo**, không copy hoặc sửa trực tiếp. Các revision/hash đã pin trong [sources.lock.json](configs/sources.lock.json). Checkpoint khởi tạo là **`xlsr2_300m.pt` (XLS-R 0.3B)**, không phải XLSR-53; metadata/hash nằm trong [checkpoints.json](configs/checkpoints.json).

## 3. Chuẩn bị môi trường

Python **>= 3.10**. Đứng tại thư mục clone repo này:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
make check
```

`make check` không cần ML runtime và không train model. Package hiện khai báo `dependencies=[]`; `pip install -e .` chỉ cài package/console commands, **không tự cài đủ môi trường ML**.

Môi trường đã dùng cho kiểm thử CPU: Python 3.10, Torch/TorchAudio 2.1.1+cu121, PyTorch Lightning 2.6.6, NumPy 1.23.5, Hydra 1.0.7, OmegaConf 2.0.6, Librosa 0.11.0. Đây là thông tin môi trường đã chạy, chưa phải một dependency lock hoặc hướng dẫn cài fresh environment hoàn chỉnh. Đường Fairseq còn cần bundled Fairseq của upstream.

Checkout hai upstream bên ngoài repo, ở đúng revisions đã pin:

```bash
# Chọn thư mục bên ngoài repo; thao tác này tải source code.
UPSTREAM_ROOT="$HOME/task-aware-upstreams"
mkdir -p "$UPSTREAM_ROOT"
git clone https://github.com/TakHemlata/SSL_Anti-spoofing.git "$UPSTREAM_ROOT/SSL_Anti-spoofing"
git -C "$UPSTREAM_ROOT/SSL_Anti-spoofing" checkout 4acaa61dcef5f7610f43aa4d0b29c4559b970cd2
git clone https://github.com/pyf98/DPHuBERT.git "$UPSTREAM_ROOT/DPHuBERT"
git -C "$UPSTREAM_ROOT/DPHuBERT" checkout c18093fe4b56a0027a80bf9b9b1a23f932cbf14c
python -m task_aware.sources --source-root "$UPSTREAM_ROOT" --verify
```

Lệnh verify chỉ đọc checkout/lock, không tải dataset/checkpoint. Chuẩn bị riêng XLS-R checkpoint, audio và protocol ở ngoài repo. Upstream checkout phải sạch khi verify.

## 4. Cách cấu hình và chạy từng bước

### 4.1. Chuẩn bị run configs

Các JSON trong [`configs/`](configs/) là **template**, còn nhiều trường `null` có chủ đích. Chúng chưa thể dùng để train ngay. Tạo bản cấu hình riêng ngoài repo:

```bash
RUN_ROOT="$HOME/task-aware-runs/experiment-01"
mkdir -p "$RUN_ROOT/configs"
cp configs/*.template.json "$RUN_ROOT/configs/"
```

Điền các config trước khi chạy: upstream root, source lock, input/output paths, SHA256/role/purpose của checkpoints, data protocols/root, seed, device, optimizer/Trainer settings và các hyperparameter còn thiếu. **Đường dẫn tương đối trong JSON được resolve theo thư mục chứa JSON**; khi copy template ra ngoài repo, phải sửa `source_lock` thành absolute path tới `configs/sources.lock.json` trong repo, cùng các đường dẫn khác cho đúng.

`check` kiểm tra schema/giá trị bắt buộc; không xác nhận toàn bộ model/data/runtime đã sẵn sàng. Templates hiện đặt `purpose=diagnostic`, `sample_only=true`; sample mode yêu cầu danh sách IDs rõ ràng. Không đổi nhãn purpose để biến checkpoint/audio giả thành evidence khoa học.

### 4.2. Step 1: fine-tune dense detector

Dùng trainer upstream `SSL_Anti-spoofing/main_SSL_LA.py`. Mục tiêu dữ liệu là ASVspoof2019 LA **train** và **dev**, với cấu trúc:

```text
ASVspoof2019_LA_train/flac/
ASVspoof2019_LA_dev/flac/
ASVspoof2019.LA.cm.train.trn.txt
ASVspoof2019.LA.cm.dev.trl.txt
```

Package chưa có `task-aware-finetune` hay config orchestration step 1. Trước khi chuyển sang bước kế tiếp, cần giữ bản SSL ban đầu, detector đã fine-tune, backend AASIST, và chuyển/extract teacher SSL sang format mà DPHuBERT sử dụng. API conversion nằm ở [conversion.py](src/task_aware/conversion.py); chưa có một lệnh tự động làm toàn bộ handoff này.

Default binding/xác minh official 2019 LA split cho step 1/3 còn thiếu; tên dataset trong JSON không tự chứng minh file protocol đúng official split.

### 4.3. Movement score và calibrate coefficient

```bash
python -m task_aware.movement check "$RUN_ROOT/configs/movement.template.json"
python -m task_aware.movement run "$RUN_ROOT/configs/movement.template.json"
```

Với structural unit `j`:

```text
S_j = sum(abs(theta_finetuned_j - theta_initial_j))
w_j = 1 / (S_j + epsilon)
```

**Manifest** là khai báo tensor/slice thuộc mỗi unit, ví dụ CNN channel, attention head hoặc FFN neuron. Chưa chốt manifest chính thức về bias, K/V, output columns và các vùng overlap. Code không tự suy ra unit membership hoặc thay sum-L1 thành mean displacement.

Chọn epsilon sau khi xem phân bố scores, rồi chạy calibration trên cấu hình joint đã điền. Calibration cho phép `prior.coefficient=null`:

```bash
python -m task_aware.calibration check "$RUN_ROOT/configs/distill_joint.template.json"
python -m task_aware.calibration run "$RUN_ROOT/configs/distill_joint.template.json" \
  --batches 32 --ratio 1.0 --device cpu \
  --output "$RUN_ROOT/calibration.json"
```

`32`, `1.0`, `cpu` là ví dụ, cần chọn phù hợp run. Calibration đo trên cùng gates/forward, không tạo optimizer:

```text
lambda_p = rho * median_batch(||grad_gate L_KD|| / ||grad_gate L_penalty_raw||)
```

Đọc coefficient trong JSON kết quả và điền vào `prior.coefficient` của config training. Giữ nguyên các inputs/settings ảnh hưởng phép đo. Đây là cân scale gradient ban đầu; **không chứng minh importance ranking đúng hoặc coefficient tối ưu EER**.

### 4.4. Step 2A: joint pruning + distillation

```bash
python -m task_aware.training check "$RUN_ROOT/configs/distill_joint.template.json"
python -m task_aware.training train "$RUN_ROOT/configs/distill_joint.template.json"
```

```text
L_joint = L_KD + lambda_p * sum_j(w_j * retention_j) + L_sparsity_constraint
```

- KD theo recipe DPHuBERT đã chọn: **L1 − raw cosine**, cộng loss của các layer **5, 14, 24**. Chỉ ba layer nhận feature-matching loss trực tiếp; gradient vẫn truyền qua các layer trước đó.
- Teacher frozen; student và projections được học.
- **50.000 optimizer steps**; target sparsity tăng tuyến tính tới `t` trong **5.000 steps** đầu.
- Base LR model/projections **2e-4**, gates **2e-2**; Lagrange dùng gradient ascent với độ lớn base LR **2e-2**. Scheduler upstream điều chỉnh LR trong run.
- `retention_probability` hoặc `forward_mask` phải chọn explicit. Target sparsity không đảm bảo actual sparsity luôn bằng target.

Output gồm native `last.ckpt` và stage artifact `student.pt` trong `output_dir` đã cấu hình.

### 4.5. Step 2B: physical pruning / export

Tạo config export từ **đúng config joint đã chạy**, đặt `resume_checkpoint` tới native checkpoint tương ứng. Tên `joint_export.json` dưới đây là file người chạy tự tạo:

```bash
python -m task_aware.training export "$RUN_ROOT/configs/joint_export.json" \
  --output "$RUN_ROOT/physical.pt" \
  --verification-batches 1 --rtol 0.0002 --atol 0.001
```

Export thực sự cắt tensor/đổi shapes, giữ projection state và kiểm tra reconstruction/reload. Masked model và model đã cắt có thể có drift do CNN/normalization; verification report ghi nhận drift, không tự chứng minh chất lượng detection.

### 4.6. Step 2C: further distillation

Điền student artifact `physically_pruned` và provenance tương ứng:

```bash
python -m task_aware.training check "$RUN_ROOT/configs/distill_further.template.json"
python -m task_aware.training train "$RUN_ROOT/configs/distill_further.template.json"
```

**25.000 optimizer steps, KD-only**, tiếp tục học weights/projections trên kiến trúc đã cắt. Không còn movement penalty, sparsity constraint, gates hoặc Lagrange multipliers. Config phải có `prior=null`, `pruning_units=[]`. Projection state được bàn giao từ physical artifact.

### 4.7. Step 3: fine-tune detector cuối

Dùng frontend `further_distilled` và AASIST backend từ step 1:

```bash
python -m task_aware.detector check "$RUN_ROOT/configs/recover.template.json"
python -m task_aware.detector run "$RUN_ROOT/configs/recover.template.json"
```

Cập nhật cả frontend và backend bằng original weighted CE `[0.1, 0.9]`; config loss phải là `upstream_weighted_CCE_0.1_0.9`. Điền epochs/LR/batch/weight decay và chọn `last` hoặc `best_dev_loss`. Số epoch “a few epochs” chưa chốt. Recovery dev hiện dùng preprocessing RawBoost theo trainer upstream.

### 4.8. Scoring và EER

```bash
python -m task_aware.detector check "$RUN_ROOT/configs/score.template.json"
python -m task_aware.detector run "$RUN_ROOT/configs/score.template.json"
python -m task_aware.evaluation check "$RUN_ROOT/configs/eer.template.json"
python -m task_aware.evaluation run "$RUN_ROOT/configs/eer.template.json"
```

Scoring dùng raw logit cột 1 của detector; **score cao hơn = bonafide**. EER dùng hàm LA/DF upstream, kiểm tra ID coverage và artifact purpose. Chưa có t-DCF CLI hoặc adapter benchmark ngoài LA/DF.

## 5. Dữ liệu và batch KD

Giữ original loader, protocol, padding và RawBoost của SSL_Anti-spoofing. Không cần đổi protocol thành manifest TSV. **Unit manifest ở mục 4.3 là manifest trọng số**, khác protocol dataset.

Adapter KD đổi `(waveform, label/ID)` thành `(stacked_waveform, lengths=None)`, giữ batch KD; fine-tune detector vẫn dùng labels. Audio được original loader đưa về 64.600 samples.

Joint template hiện liệt kê 2019 LA train, 2021 LA và 2021 DF. `concat_proportional` nối các nguồn, không dùng ratio riêng. Duyệt hết còn phụ thuộc số steps, shuffle, drop-last và sample selection. Chưa có In-the-Wild nên chưa đủ pool của paper; dữ liệu dùng cho distillation không còn là held-out evaluation của chính run đó.

Joint/further batch **39**, accumulation **1** là quy đổi xấp xỉ từ budget 160 giây/batch/device của DPHuBERT với waveform dài 4,0375 giây; không tương đương hoàn toàn variable-length batching/global batch upstream. Further template hiện chỉ có 2019 LA train; dataset pool cuối cùng cho stage này chưa chốt.

## 6. Đã kiểm thử và chưa hoàn thành

**Đã kiểm thử kỹ thuật:**

- 10 stdlib tests, config/source/tracked-file checks.
- Full XLS-R checkpoint conversion/parity và một số export/original detector smoke checks.
- Pipeline với model nhỏ 24 layer/audio giả: joint → physical pruning → further KD → recovery → scoring/EER; hai gate estimators và gradient calibration.
- Resume tại epoch boundary trên CPU trong điều kiện đã thử. Resume giữa epoch bị từ chối do thiếu loader cursor; export từ checkpoint giữa epoch vẫn có thể thực hiện.

Các smoke scripts, audio giả, checkpoints, logs và báo cáo chi tiết thuộc workspace local, **không có trong clone GitHub**. Unit tests trong repo không thay thế integration run với ML runtime.

**Còn cần hoàn thiện/chốt:**

- Entrypoint/config step 1 và teacher/backend handoff; conversion orchestration; official dataset split binding.
- Manifest chính thức; epsilon, rho, target sparsity, projection policy, optimizer/Trainer settings còn `null`, recovery epochs và parameter accounting.
- Further LR template đang là `2e-4`; có khác default DPHuBERT `1e-4`, chưa chốt. Các con số template không tự chứng minh khôi phục đầy đủ paper.
- Audit output/importance trước/sau step 1: đã có script chẩn đoán **local**, chưa tích hợp package/CLI hoặc push các script đó. Chưa đo trên checkpoint fine-tune chính thức. Cần kiểm tra usefulness bằng rollback, vai trò bằng ablation và redundancy bằng conditional/pair ablation; movement magnitude một mình chưa xác nhận ba điều này.
- Full GPU/distributed run, full-size calibration/joint/further, kết quả EER benchmark và Params/FLOPs comparison.

Không có training result khoa học nào được suy ra từ smoke test audio giả.

## 7. CLI tra cứu nhanh

| Console command sau khi install | Module tương đương |
|---|---|
| `task-aware` | `python -m task_aware.audit` |
| `task-aware-sources` | `python -m task_aware.sources` |
| `task-aware-movement` | `python -m task_aware.movement` |
| `task-aware-calibrate` | `python -m task_aware.calibration` |
| `task-aware-distill` | `python -m task_aware.training` |
| `task-aware-detector` | `python -m task_aware.detector` |
| `task-aware-eer` | `python -m task_aware.evaluation` |

Dùng `--help` để xem arguments. [`baseline.json`](configs/baseline.json) là hồ sơ paper/audit ban đầu, không phải run config; các unresolved flags trong đó và source lock không phải báo cáo tự động về mức hoàn thiện mới nhất. Đối chiếu README này, stage templates và implementation khi chuẩn bị run.


## 8. Lưu và lặp lại thí nghiệm weight diagnostics sau fine-tune

Bộ script `scripts/weight_diagnostics/` lưu cách đo, control, manifest và cách sinh
báo cáo cho checkpoint bất kỳ. Output luôn nằm **ngoài repo**, trong một thư mục
mới; không ghi đè pilot cũ, không sửa checkpoint hay job training. Mỗi run lưu
SHA-256 của initial/tuned, code đo, input audio và manifest cùng nhãn run.
Các kết luận số của pilot không được gắn cứng vào báo cáo checkpoint mới.

### 8.1. Các phép đo được lưu

| TN | Đo gì | Cách đọc và giới hạn |
|---|---|---|
| 1 | Số tham số, scale `mean(abs(W_init))`, P95/P05, Spearman theo layer/family | Scale khác nhau chưa tự chứng minh importance sai; P95/P05 không phải CI |
| 2 | Raw `sum(abs(delta))`, mean `raw/N`, relative `raw/L1(W_init)`; top/bottom overlap; membership | Mean chỉ bỏ cardinality; N bằng nhau thì ranking raw/mean giống nhau; overlap thấp không xác nhận bên nào tốt |
| 3 | Nhân V và bias V với c, chia output columns cho c ở CẢ hai checkpoint | Giữ contribution của head, nhưng raw movement có thể đổi; thử bất biến, không phải bằng chứng EER |
| 4 | Zero từng head và 24 FFN neuron; so score với ảnh hưởng trên audio riêng | `H=E(abs(loss_after-loss_base))` là ảnh hưởng không xét dấu, khác utility có dấu |
| 5 | Cắt cùng số unit theo raw/relative/Taylor/Fisher/energy; random 3 seeds | So CE/EER, paired speaker-bootstrap 95% CI; chưa phải full joint KD/recovery |
| 6 | Rollback 12 FFN neuron về pretrained so với zero contribution | Tách adaptation khỏi current utility; hiệu ứng nhỏ cần đọc cùng numerical control |
| 7 | Norm ratio, net shrinkage fraction, cosine delta/initial, contribution energy | Co norm có thể làm movement lớn; chưa quy được nguyên nhân cho weight decay |

Membership thăm dò được ghi trong `checkpoint.json`: conv weight output row+bias;
FFN fc1 row+bias+fc2 column; head Q/K/V rows+bias+out-projection columns. Loại shared
output bias, normalization và downstream conv slices. Không tự coi đây là manifest
chính thức của tác giả hoặc đổi prior trong pipeline production.

**TN3 chi tiết.** Với `head=A(XV+bV)O`, đặt `V'=cV`, `bV'=cbV`, `O'=O/c`.
Q/K không đổi, nên contribution giữ nguyên. Ví dụ scalar initial V/O=1/2,
finetuned=1.1/2.2: output ở hai endpoint là 2x/2.42x, raw=0.3. Đổi c=10
cho cả hai endpoint vẫn có output 2x/2.42x, nhưng raw=1.02. Script mặc định c=100,
chọn head raw thấp nhất mỗi layer trước biến đổi, lưu score/rank trước và sau.
Control số học dùng real weights + fixed synthetic attention, FP64, head 0 tại
layer index 0/12/23; không gọi đây là audio/EER full-model test. Scale=100 là stress
test có chủ đích, không phải mức chênh scale tự nhiên quan sát được.

### 8.2. Runtime và chạy checkpoint-only (TN1–3)

Dùng runtime Torch/Fairseq đã xác minh ở mục 3. Dependencies bổ sung cho diagnostics:

```bash
python -m pip install -r scripts/weight_diagnostics/requirements.txt
```

Ví dụ sau khi fine-tune hoàn tất, đứng ở repo. Các biến trỏ tới file local của bạn:

```bash
PYTHON="$HOME/miniforge3/envs/thowo/bin/python"
INITIAL="$HOME/datasets/xlsr2_300m.pt"
TRAINING_DIR="$HOME/thuhb/dense-finetune/models/model_LA_weighted_CCE_100_2_1e-06_full_dense"
RUN_ROOT="$HOME/thuhb/weight-diagnostics-final-best"

"$PYTHON" scripts/weight_diagnostics/run.py \
  --initial "$INITIAL" \
  --finetuned "$TRAINING_DIR/best.pth" \
  --label final-best \
  --output "$RUN_ROOT" \
  --gauge-scale 100 \
  --completed-training-state "$TRAINING_DIR/resume_state.json"
```

`--completed-training-state` từ chối chạy nếu `next_epoch < num_epochs`; đây là
kiểm tra khi bạn chạy lệnh, **không phải scheduler tự chờ**. Bỏ flag này nếu chủ
đích đo checkpoint trung gian. Để đo final-latest, dùng `latest.pth`, nhãn
`final-latest` và thư mục output khác. Best là model được chọn bằng dev loss;
latest là model ở epoch cuối; không gọi hai checkpoint này là một.

Có thể thêm `--reference-units /path/to/early/best_units.csv` để so rank với pilot
cũ; script align bằng family/layer/unit và từ chối membership không khớp.

### 8.3. Chạy đầy đủ TN1–7 trên audio thật

Dùng các đối số ở trên và thêm:

```bash
  --audio \
  --trainer-root "$HOME/thuhb/dense-trainer/SSL_Anti-spoofing" \
  --audio-root "$HOME/datasets/asvspoof2019/LA/ASVspoof2019_LA_dev" \
  --device cuda \
  --cuda-memory-fraction 0.035
```

Đây là phần nối thêm vào cùng lệnh `run.py`, không phải một shell command độc lập.
`--device cpu` chạy hoàn toàn CPU. Chế độ CUDA vẫn tạo prefix/calibration trên CPU,
chỉ đưa block cuối/backend lên GPU; fraction giới hạn PyTorch allocator, không bao
gồm toàn bộ driver/context overhead. Không dừng hoặc sửa job GPU khác.

Manifest `configs/weight_diagnostics.samples.json` lưu cố định public protocol IDs:
48 calibration (24 bona fide + 4 mỗi attack A01–A06), 96 evaluation (48 bona fide +
8 mỗi attack), speaker/ID không trùng; 24 FFN single units và 12 rollback units.
Seed random masks=11/22/33. Cùng IDs/cohorts ở lần cuối để so với pilot, không chọn
lại audio thuận lợi. Không commit audio, checkpoints hoặc tensor cache.

Giữ nguyên loader/padding 64600 samples, 16 kHz, eval mode, không RawBoost. Audio
pilot chỉ block 24 (index 23), **không phải sparsity toàn model**. Budgets head
1/2/4/8 trên 16; FFN 204/409/1024/2048 trên 4096. Negative control bỏ raw CAO
thay vì raw thấp. Cache kiểm tra checkpoint+initial+audio bytes+manifest+trainer
fingerprints; logits suffix phải khớp native full-forward trước khi đo, rồi
kiểm tra restore baseline sau sweep. Checkpoint thay đổi giữa các phase làm run
thất bại để tránh so score và weights từ hai model khác nhau.

### 8.4. Artifact và mẫu báo cáo

- `run_config.json`, `status.json`: input, nhãn, trạng thái từng phase; chỉ
  `status=complete` mới là run đầy đủ, lỗi có log riêng.
- `checkpoint.json`, `units.csv`, `layers.csv`, `head_gauge.csv`: provenance,
  thống kê và từng kết quả biến đổi scale.
- `audio/protocol.json`, `scores.csv`, `interventions.json`: cách đo, score và
  danh sách unit can thiệp. `predictions.npz`, `labels.npy`: logits theo audio.
- `audio/summary.json/csv`: CE tính float64, H, delta CE có dấu, EER theo original
  bona-fide logit; bootstrap paired theo 10 evaluation speakers, 5000 draws.
- `audio/direction.json`, `direction_units.csv`, `verification.json`: shrinkage,
  fingerprint, parity và null control. `experiments.png/svg`, `shrinkage.png/svg`
  là hình standalone để so/export.
- `REPORT.md`: giải thích từng TN, bảng số tự sinh, dấu của CI, giới hạn và phương
  pháp thay thế. Mọi artifact này ở output ngoài repo.

Báo cáo luôn phân biệt: (a) đổi ranking/biểu diễn, (b) dự báo ảnh hưởng khi bỏ unit,
(c) CE/EER của full joint KD/recovery. Mean/relative chỉ sửa một phần giả thuyết;
Taylor=`E(abs(dL/dz))`, empirical Fisher proxy=`0.5E((dL/dz)^2)` cần calibration có
label; energy không cần label nhưng vẫn cần audio. Fisher proxy không phải Hessian
chính xác. Có thể đề xuất residual movement sau loại co đều hoặc hybrid prior,
nhưng phải đánh dấu **chưa kiểm định** nếu chưa ablate.

Đọc kết quả cùng budget và family; xem cả kết quả chống lại hypothesis, random
seeds và negative controls. Không đổi diễn giải H thành utility có ích. Không kết
luận cải thiện EER nếu chỉ CE thay đổi. Dev từng dùng chọn checkpoint; 96 audio và
10 speaker ít, CI chưa hiệu chỉnh multiple comparisons. Muốn xác nhận phương pháp
thay thế cần full-split/OOD mới, nhiều seed, cùng KD/schedule/Params/FLOPs và cùng
chính sách calibrate lambda. Pilot không tự thay đổi production importance prior.

Bộ scripts hỗ trợ XLS-R 24 layers, embed 1024, 16 heads, FFN 4096 và original
XLSR-AASIST. Không tự suy unit membership cho kiến trúc khác.

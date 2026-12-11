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

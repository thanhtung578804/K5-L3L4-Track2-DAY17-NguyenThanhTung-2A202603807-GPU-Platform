# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Thanh Tùng
- **MSSV:** `2A202603807` ([student.txt](../../submission/student.txt))
- **Lớp:** K5 · L3/L4 · Track 2
- **Email:** thanhtung5704@gmail.com
- **Link repo bài nộp:** https://github.com/thanhtung578804/K5-L3L4-Track2-DAY17-NguyenThanhTung-2A202603807-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** 01/12/2026
- **Môi trường S1 và laptop S2:** Laptop Windows 11 (`AMD64`, 8 luồng logic, Python `3.12.13`), GPU rời **NVIDIA GeForce RTX 3060 Laptop GPU** (`sm_86`, 6144 MiB GDDR6, Driver `555.97`, PyTorch `2.6.0+cu124`, cuDNN `90100`).
- **Nguồn S1:** **Số đo GPU thật của chính mình** trên RTX 3060 Laptop GPU ([env.json](../../results/env.json), [s1.json](../../results/s1.json)) — không dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

Bài làm thực hiện đầy đủ 5 checkpoint (CP1–CP5) với toàn bộ số đo thật trên máy cá nhân:
1. **CP1:** Khai báo MSSV `2A202603807`, kiểm tra môi trường laptop ([local.json](../../results/local.json)), bật lại GPU rời RTX 3060 (từ Eco Mode → Standard), tự cài PyTorch `2.6.0+cu124` vào `.venv`, xác minh qua `check env` ([env.json](../../results/env.json)) và tạo bộ 10k ảnh `data/cifar10k.npz`.
2. **CP2 (S1 — Một GPU):** Profile `baseline` trước khi sửa code (phát hiện `waiting for data = 30.3 ms/step`), tối ưu từng bước theo từng commit (`batch128` → `gpu_preproc` → `amp_fp16`), đo thêm 1 lượt không giúp ích (`workers4_bad`) và export `amp_fp16` (`17,388 img/s`, `18.50×` infer, `p95 = 11.40 ms`, `T_cold = 0.50 s`, `agreement = 0.996`) sang [results/s1.json](../../results/s1.json).
3. **CP3–CP4 (S2 — Cụm worker & Autoscaler):** Lưu và commit dự đoán [predictions.yaml](../../submission/s2/predictions.yaml) (`2f46c3e`) **trước** khi đo matrix; sửa `demo_spawn.py` và `executors.py` (`spawn` + pickle + `asyncio.Semaphore`); đo đủ 12/12 ô matrix và đường scaling W1 (`s ≈ 0.353`); sửa 2 lỗi `shard.py` (`imbalance = 1.03×`, 0 mất/trùng); cài đặt `policy_queue` đạt `0.72×–0.99×` chi phí tham chiếu trên seed công khai; chạy lại autoscale theo `T_cold = 0.50 s` thật từ S1 và export [results/s2.json](../../results/s2.json).
4. **CP5 (S3 — Thiết kế 100×):** Thiết kế hệ thống **LogiX-VN Parcel Vision Sorting** cho 100 trạm (`peak_rps = 3,500`, `SLO p95 ≤ 150 ms`, 3 tầng, 5 GPU NVIDIA L4 peak, KEDA scale theo `queue_depth`, 3 manifest Kubernetes và 3 failure mode cụ thể), đạt **22/22** kiểm tra `s3 check`.

---

## 3. Kết quả và bằng chứng

### S1 — GPU
- **Tài liệu phân tích:** [STACK.md](../../submission/s1/STACK.md) (kèm verification ladder cài GPU local) và [OPTIMISE.md](../../submission/s1/OPTIMISE.md).
- **Code & số đo:** [lab/s1/pipeline.py](../../lab/s1/pipeline.py), [results/env.json](../../results/env.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), [results/s1.json](../../results/s1.json).
- **Các tag đã đo & commit tương ứng:**
  - `baseline` (`32dfb95`, [bench_baseline.json](../../results/s1/bench_baseline.json)): train `544.8 img/s`, infer `939.8 img/s`, p95 `13.28 ms`, cold `0.36 s`, agreement `1.000`.
  - `batch128` (`a29f3d1`, [bench_batch128.json](../../results/s1/bench_batch128.json)): train `1,302.6 img/s` (`2.39×`), infer `2,289.1 img/s` (`2.44×`), agreement `1.000`.
  - `gpu_preproc` (`54badf8`, [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json)): train `1,195.3 img/s` (`2.19×`), infer `8,955.1 img/s` (`9.53×`), agreement `0.996`.
  - `amp_fp16` *(exported, `6dac6b0` / `ae11055`*, [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json)): train `1,111.2 img/s` (`2.04×`), infer **`17,388.1 img/s` (`18.50×`)**, p95 **`11.40 ms`**, cold `0.50 s`, agreement `0.9955`.
  - `workers4_bad` *(thay đổi không giúp ích, `431d3a1`*, [bench_workers4_bad.json](../../results/s1/bench_workers4_bad.json)): `NUM_WORKERS=4` trên Windows `spawn` làm infer sập xuống `192.2 img/s` (`0.20×`) và `cold` vọt lên `9.74 s` do chi phí khởi tạo 4 process lớn hơn nhiều thời gian tính GPU.

### S2 — Cụm worker
- **Dự đoán & phân tích:** [predictions.yaml](../../submission/s2/predictions.yaml) (commit `2f46c3e` **trước** matrix), [FINDINGS.md](../../submission/s2/FINDINGS.md).
- **Code & số đo:** [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py), [shard.py](../../lab/s2/shard.py), [policy.py](../../lab/s2/policy.py), [results/s2.json](../../results/s2.json):
  - Matrix 12/12 ô: [matrix.json](../../results/s2/matrix.json) (commit `a097f5c`).
  - Đường scaling W1 (1, 2, 4, 8 processes): [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (commit `82a9fb1`, Amdahl `s ≈ 0.353`).
  - Chia dữ liệu: [shard.json](../../results/s2/shard.json) (`6000/6000` xử lý đúng 1 lần, `imbalance = 1.03×`, commit `0002090`).
  - Autoscaler (đồng bộ theo `T_cold = 0.50 s` thật từ S1, commit `ae11055`): [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95_wait = 114 s`, `cost = 16,559`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95_wait = 0 s`, `cost = 395`).

### S3 — Thiết kế scale
- **Thiết kế & số liệu:** [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) (trả lời đủ 8 câu hỏi cho ứng dụng **LogiX-VN Parcel Vision Sorting — 100 trạm**).
- **Manifests (3 file YAML):**
  - [01-vision-inference-deployment.yaml](../../submission/s3/manifests/01-vision-inference-deployment.yaml) (`Deployment` + `Service`, `nvidia.com/gpu: 1`, `readinessProbe` `/ready`)
  - [02-keda-scaledobject.yaml](../../submission/s3/manifests/02-keda-scaledobject.yaml) (KEDA `ScaledObject` theo `redis-streams` `queue_depth`)
  - [03-pdb-and-kueue.yaml](../../submission/s3/manifests/03-pdb-and-kueue.yaml) (`PodDisruptionBudget` + `ClusterQueue`/`LocalQueue` Kueue)
- **Bonus:** Đã tự kích hoạt lại GPU rời và cài đặt PyTorch CUDA (`torch 2.6.0+cu124`) trên máy local kèm verification ladder 4 bước trong [STACK.md](../../submission/s1/STACK.md).

---

## 4. Quyết định kỹ thuật

1. **Chuyển tiền xử lý ảnh lên GPU (`54badf8`) trước khi bật AMP (`6dac6b0`):** Profile baseline cho thấy `waiting for data = 30.3 ms/step`. Nếu chỉ bật AMP khi còn data-bound thì GPU vẫn phải ngồi chờ CPU PIL resize. Đưa resize/normalize lên GPU giúp infer tăng `2,289 → 8,955 img/s`, sau đó AMP FP16 + `channels_last` đẩy tiếp lên `17,388 img/s`.
2. **Dùng `queue_depth` thay cho CPU ở S2 & S3 (`0002090`):** Trên hệ thống IO-bound, CPU chỉ đạt tối đa 15% nên HPA theo CPU không bao giờ scale (`p95_wait = 114 s`). `policy_queue` ước lượng tốc độ đến + xả backlog theo `cold_s` + cửa sổ chống scale-down vội giúp giảm `p95_wait` về `0 s` (`T_cold = 0.5 s`) và đánh bại policy tham chiếu trên mọi seed công khai (`0.72×–0.99×`).
3. **Con số bảo vệ trong vấn đáp — `replicas_peak = 5` của tầng `vision-inference` (S3):**
   - *Nguồn & công thức:* `⌈λ · share / (X · ρ)⌉ = ⌈3500 × 1.0 / (1200 × 0.7)⌉ = ⌈4.17⌉ = 5` replica (đơn vị: pod/GPU NVIDIA L4). Trong đó `X = 1,200 img/s` là mức sản lượng bảo thủ suy ra từ mức đo `17,388 img/s` ở S1 (`batch=256` local) khi giảm dynamic batch xuống `32` + cộng overhead gRPC/Triton để giữ `SLO p95 ≤ 150 ms`.
   - *Nếu đầu vào đổi:* Nếu `λ_peak` tăng gấp đôi lên `7,000 rps` (hoặc `X` giảm một nửa), `replicas_peak` tăng thành `⌈7000 / 840⌉ = 9` GPU (hoặc nâng batch từ 32 → 64 để tăng `X` nhưng phải đánh đổi tăng `p95` ~15 ms).

---

## 5. Khó khăn và cách xử lý

1. **GPU rời RTX 3060 ban đầu bị ẩn (`CM_PROB_PHANTOM`):** Laptop ASUS ở chế độ Eco Mode ngắt điện dGPU nên `nvidia-smi` báo lỗi quyền và ban đầu phải tạm dùng fixture dự phòng. Sau khi kiểm tra `Get-PnpDevice -Class Display`, chuyển GPU Mode sang **Standard**, cài `torch==2.6.0+cu124` qua `uv` và đo lại toàn bộ S1 trên RTX 3060 thật (sau đó chạy lại `s2 autoscale` + `s2 export` để đồng bộ `T_cold_s = 0.50 s`).
2. **Lỗi `fingerprint()` khi `nvidia-smi.exe` báo lỗi quyền lúc tắt GPU:** Khi chạy `s2 matrix` lúc dGPU đang tắt, `C:\Windows\System32\nvidia-smi.exe` in thông báo lỗi ra stdout khiến hàm `fingerprint()` (file FROZEN `lab/common.py`) bị `ValueError` khi unpack 4 cột. Đã xử lý bằng cách thu gọn `PATH` về `.venv\Scripts` khi chạy `s2 matrix`/`s2 scale` mà không chỉnh sửa bất kỳ file FROZEN nào.
3. **Tải CIFAR-10 từ `cs.toronto.edu` quá chậm (~5% sau 3 phút):** Đã tải `cifar-10-python.tar.gz` từ mirror Google Cloud Storage vào `data/raw/` (24 giây) rồi chạy `python run.py s1 data` để torchvision tự xác minh MD5 và tạo `data/cifar10k.npz`.

---

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5:** Hoàn thành toàn bộ 5/5 checkpoint (`python run.py status`: **14/14**; `python run.py s3 check`: **22/22**).
- **Ước tính điểm script (`python run.py grade`):** **67 / 67 điểm script** (S1: 25/25, S2: 30/30, S3: 12/12; không có cảnh báo FROZEN). Phần điểm TA (**33 điểm** đánh giá nội dung & vấn đáp 2 phút) và điểm bonus (+1đ cài GPU local) chưa chấm.
- **Khai báo sử dụng công cụ AI:** Có sử dụng trợ lý AI (Antigravity) để kiểm tra lỗi môi trường Windows (`spawn`, `nvidia-smi`, mirror tải CIFAR-10), gợi ý cấu trúc tối ưu `lab/s1/pipeline.py`, `lab/s2/executors.py`, `shard.py`, `policy.py`, và rà soát công thức sizing/manifest S3. Toàn bộ số đo trong `results/` đều do lệnh `run.py` thực thi trực tiếp trên phần cứng của chính mình và đã tự kiểm chứng bằng `status`, `s3 check`, `grade`.

---

## 7. Tài liệu tham khảo

- Tài liệu đề bài và hướng dẫn trong repo: `README.md`, `docs/setup.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `RUBRIC.md`, `RULES.md`.
- Tài liệu chính thức PyTorch (AMP `torch.amp.autocast`, `GradScaler`, `channels_last`, `DataLoader` multiprocessing): https://pytorch.org/docs/stable/
- Dữ liệu CIFAR-10 (Krizhevsky 2009), tải qua mirror Google Cloud Storage (`storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz`) và xác minh MD5 bởi `torchvision.datasets.CIFAR10`.
- Tài liệu Kubernetes (`Deployment`, `readinessProbe`, `PodDisruptionBudget`), KEDA (`ScaledObject` Redis Streams), và Kueue (`ClusterQueue`, `LocalQueue`).

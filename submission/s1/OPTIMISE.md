# S1 · Nhật ký tối ưu pipeline GPU (`lab/s1/pipeline.py`)

> Đo thực tế trên **NVIDIA GeForce RTX 3060 Laptop GPU** (`sm_86`, 6 GB VRAM, `torch 2.6.0+cu124`). Toàn bộ số liệu lấy trực tiếp từ `results/s1/profile_baseline_summary.json` và `results/s1/bench_*.json`, không sửa tay.

## 1. Chẩn đoán nút thắt trước khi sửa (`baseline` profile)

Chạy `python run.py s1 profile --tag baseline` ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)) và `python run.py s1 bench --tag baseline` ([bench_baseline.json](../../results/s1/bench_baseline.json)):
- **Profile median mỗi step:**
  - `waiting for data`: **30.3 ms** (~32% thời gian mỗi bước; `enumerate(DataLoader)` chiếm **25.80%** tổng thời gian CPU) do `ParcelImages.__getitem__` dùng `PIL.Image.resize` phóng ảnh 32×32 → 64×64 và chuẩn hóa từng ảnh tuần tự trên 1 luồng CPU (`NUM_WORKERS = 0`).
  - `move+compute`: **63.7 ms** do `BATCH_SIZE = 16`, `INFER_BATCH = 16` quá nhỏ trên RTX 3060 (lãng phí SM, chi phí launch kernel lớn, gọi `aten::to` 3,640 lần và `loss.item()` ép đồng bộ CPU–GPU ở mọi step).
- **Mốc `baseline`:**
  - Train: **544.8 img/s** (18.4 s/epoch, `loss_tail_mean = 1.9055`)
  - Infer: **939.8 img/s** (`p50 = 7.35 ms`, `p95 = 13.28 ms`, `cold = 0.36 s`, `agreement = 1.000`)

---

## 2. Bảng tổng hợp các lượt tối ưu (mỗi lượt đổi 1 yếu tố)

| Tag | Commit | Thay đổi chính | Train (`img/s`) | Train × | `loss_tail` | Infer (`img/s`) | Infer × | `p95 (ms)` | `cold (s)` | Agreement |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `32dfb95` | Starter (`batch=16`, PIL CPU, fp32) | 544.8 | 1.00× | 1.9055 | 939.8 | 1.00× | 13.28 | 0.36 | 1.0000 |
| `batch128` | `a29f3d1` | `BATCH_SIZE=128`, `INFER_BATCH=256` | **1,302.6** | **2.39×** | **1.7254** | 2,289.1 | 2.44× | 25.24 | 0.57 | 1.0000 |
| `gpu_preproc` | `54badf8` | Truyền `uint8`, resize/norm trên GPU, `pin_memory`, bỏ `.item()` sync | 1,195.3 | 2.19× | 1.7455 | 8,955.1 | 9.53× | 26.68 | 0.41 | 0.9960 |
| **`amp_fp16`** *(exported)* | `6dac6b0` | AMP FP16 (`autocast` + `GradScaler`) + `channels_last` + `cudnn.benchmark` | 1,111.2 | 2.04× | 1.7568 | **17,388.1** | **18.50×** | **11.40** | **0.50** | **0.9955** |
| `workers4_bad` *(không giúp)* | `431d3a1` | Tăng `NUM_WORKERS=4` trên Windows `spawn` | 576.0 | 1.06× | 1.7483 | **192.2** | **0.20×** | 108.40 | 9.74 | 0.9975 |

---

## 3. Phân tích từng lượt (Nút thắt → Thay đổi → Trước/Sau → Vì sao)

### Lượt 1 · `batch128` (`a29f3d1`)
- **Nút thắt:** `BATCH_SIZE=16` và `INFER_BATCH=16` tạo quá nhiều bước nhỏ (625 step train / 125 step infer), GPU không bão hòa và phải đồng bộ CPU–GPU liên tục.
- **Đổi gì:** Tăng `BATCH_SIZE = 128`, `INFER_BATCH = 256` (chưa đụng tiền xử lý hay precision).
- **Trước → Sau:** Train `544.8 → 1,302.6 img/s` (**2.39×**, `loss_tail` cải thiện `1.9055 → 1.7254`); Infer `939.8 → 2,289.1 img/s` (**2.44×**), `p95` tăng `13.28 → 25.24 ms` vì mỗi batch xử lý nhiều ảnh hơn 16×; `agreement = 1.000`.
- **Vì sao:** Giảm 8×–16× số lần launch kernel và `.item()` sync, tận dụng song song tốt hơn trên SM của RTX 3060, nhưng vẫn còn bị chặn mạnh bởi PIL resize trên CPU.

### Lượt 2 · `gpu_preproc` (`54badf8`)
- **Nút thắt:** Sau khi tăng batch, phần lớn thời gian còn lại bị CPU `PIL.Image.resize` + `ToTensor/Normalize` giữ chân, đồng thời truyền tensor `float32 64×64` qua PCIe rất tốn băng thông.
- **Đổi gì:** `ParcelImages` trả thẳng tensor `uint8 32×32×3`; bật `pin_memory=True` + `non_blocking=True`; chuyển `permute + float/255 + F.interpolate(64×64, bilinear, antialias=True) + normalize` lên GPU; bỏ `loss.item()` trong vòng lặp (chỉ `.cpu().tolist()` cuối epoch) và dùng `opt.zero_grad(set_to_none=True)`.
- **Trước → Sau:** Infer nhảy vọt `2,289.1 → 8,955.1 img/s` (**9.53×** baseline, `agreement = 0.9960 ≥ 0.98`); Train giữ `1,195.3 img/s` (`2.19×` baseline, `loss_tail = 1.7455`).
- **Vì sao:** Dữ liệu truyền qua PCIe giảm **16×** (`uint8 32×32` vs `float32 64×64`) và GPU resize cả batch song song trong vài trăm micro-giây thay vì CPU làm tuần tự.

### Lượt 3 · `amp_fp16` (`6dac6b0`) — **Lượt được export sang `results/s1.json`**
- **Nút thắt:** Sau khi hết data-bound, pipeline chuyển sang compute/memory-bandwidth bound ở tầng Conv2d FP32; chưa kích hoạt Tensor Cores của Ampere (`sm_86`).
- **Đổi gì:** Bật `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` cho train, `channels_last` + `autocast("cuda", dtype=torch.float16)` cho inference, và `torch.backends.cudnn.benchmark = True`.
- **Trước → Sau:** Infer tăng gần gấp đôi từ `8,955.1 → 17,388.1 img/s` (**18.50×** baseline!), `p95` giảm mạnh từ `26.68 → 11.40 ms` (thậm chí thấp hơn cả `baseline` batch 16!), `cold = 0.50 s`, `agreement = 0.9955`. Train đạt `1,111.2 img/s` (`2.04×` baseline — thấp hơn nhẹ so với `batch128` vì `cudnn.benchmark` tốn thời gian autotune ngay trong epoch duy nhất).
- **Vì sao:** Tensor Cores FP16 + layout NHWC (`channels_last`) tăng mạnh thông lượng phép nhân chập và giảm một nửa băng thông bộ nhớ activation/weights.

### Lượt 4 · `workers4_bad` (`431d3a1`) — **Thay đổi không giúp ích (thậm chí làm chậm nghiêm trọng)**
- **Giả thuyết kiểm chứng:** Liệu tăng `NUM_WORKERS = 4` cho `DataLoader` có giúp nạp dữ liệu nhanh hơn nữa không?
- **Đổi gì:** Chỉ đổi `NUM_WORKERS = 0 → 4` trên nền `amp_fp16`.
- **Trước → Sau:** Train **tụt từ `1,111.2 → 576.0 img/s`** (`17.4 s`), Infer **sập từ `17,388.1 → 192.2 img/s`** (`0.20×` — chậm hơn cả baseline 5×!), `cold` vọt từ `0.50 s → 9.74 s`, `p95` vọt từ `11.40 ms → 108.40 ms`.
- **Vì sao không giúp ích:** Trên Windows, `DataLoader` bắt buộc dùng `spawn`. Mỗi lần khởi tạo `DataLoader` cho 1 epoch ngắn (hay 2,000 ảnh test chỉ chạy hết `~0.11 s` trên GPU), việc spawn 4 tiến trình Python mới, import lại PyTorch và pickle/copy mảng `ParcelImages` tốn gần **~9 giây overhead** — lớn hơn hàng chục lần so với thời gian tính thực sự của GPU. Khi dữ liệu đã nằm gọn trong RAM và tiền xử lý đã đưa lên GPU, `NUM_WORKERS = 0` vượt trội hoàn toàn.

---

## 4. Kết luận xuất sang S2 & S3 (`results/s1.json`)

Đã khôi phục `NUM_WORKERS = 0` về đúng cấu hình `amp_fp16` và xuất [results/s1.json](../../results/s1.json):
- `X_gpu_img_s = 17,388.05 img/s` (batch 256)
- `p50_ms = 9.54 ms`, `p95_ms = 11.40 ms`
- `T_cold_s = 0.50 s` (nạp weights từ SSD cục bộ + 1 batch warmup)

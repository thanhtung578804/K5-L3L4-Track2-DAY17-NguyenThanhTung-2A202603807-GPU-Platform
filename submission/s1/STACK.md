# S1 · GPU Software & Hardware Stack

> Toàn bộ số liệu dưới đây đo trực tiếp trên GPU rời local của máy cá nhân và được ghi nhận trong [results/env.json](../../results/env.json).

## 1. Chuỗi từ phần cứng đến framework trên máy đo (`results/env.json`)

```text
[Phần cứng GPU]            NVIDIA GeForce RTX 3060 Laptop GPU
                           (kiến trúc Ampere, Compute Capability 8.6 / sm_86, 6144 MiB GDDR6, Tensor Cores FP16/BF16/TF32)
        │
        ▼
[OS / Kernel Driver]       Windows 11 (AMD64, WDDM) · NVIDIA Driver 555.97
                           (hỗ trợ tối đa CUDA Driver API 12.5 qua nvcuda.dll)
        │
        ▼
[CUDA Runtime & Thư viện]  CUDA Runtime 12.4 (cu124 đi kèm wheel PyTorch) · cuDNN 90100 (9.1.0) · cuBLAS
        │
        ▼
[Deep Learning Framework]  Python 3.12.13 · PyTorch 2.6.0+cu124 · torchvision 0.21.0+cu124
        │
        ▼
[Ứng dụng Lab 17]          lab/s1/pipeline.py (ResNet-18 train 1 epoch + batched inference trên 10k ảnh 64×64)
```

### Verification Ladder (cài đặt GPU local — phục vụ mục Bonus)
1. **Tầng phần cứng / OS:** Bật lại GPU rời từ chế độ Eco → Standard trên laptop ASUS (`Get-PnpDevice -Class Display` chuyển từ `CM_PROB_PHANTOM` sang `OK`).
2. **Tầng Driver:** Chạy `nvidia-smi` → xác nhận `NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB)`, `Driver Version: 555.97`, `CUDA Version: 12.5`.
3. **Tầng Framework (PyTorch CUDA):** Cài đặt wheel khớp phiên bản driver (`cu124 ≤ 12.5`) vào `.venv` bằng `uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124` → `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`.
4. **Tầng xác minh end-to-end:** Chạy `python run.py check env` → `✓ GPU visible to PyTorch: NVIDIA GeForce RTX 3060 Laptop GPU`, `capability: [8, 6]`, `cudnn: 90100`, lưu bằng chứng tại [results/env.json](../../results/env.json).

---

## 2. Trả lời hai câu hỏi về tương thích stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?
- **Lỗi gặp phải:** Khi khởi tạo CUDA context (gọi `.to("cuda")` hoặc `torch.cuda.init()`), chương trình báo `RuntimeError: The NVIDIA driver on your system is too old (found version ...)` hoặc mã lỗi CUDA `cudaErrorInsufficientDriver` (`CUDA driver version is insufficient for CUDA runtime version`), và `torch.cuda.is_available()` có thể trả `False` kèm cảnh báo.
- **Tầng xảy ra lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (đi kèm trong wheel PyTorch, ví dụ `cu126`) và NVIDIA Driver (tầng OS/Kernel, `nvcuda.dll` / `libcuda.so`)**. Driver quy định trần phiên bản CUDA tối đa mà hệ thống hỗ trợ (máy này Driver `555.97` hỗ trợ tối đa CUDA `12.5`, nên cài wheel `cu124` là tương thích, còn wheel yêu cầu CUDA `12.6+` sẽ lỗi).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`RTX 3060 Laptop GPU`, `sm_86`) sẽ ra sao?
- **Hiện tượng:** `sm_90` là kiến trúc **Hopper** (H100), mới hơn kiến trúc **Ampere (`sm_86`)** của RTX 3060. Nếu binary/image chỉ chứa mã máy SASS cho `sm_90` (không kèm SASS `sm_86` và không có PTX của thế hệ `≤ 8.6` — vì PTX chỉ tương thích tiến lên kiến trúc mới hơn chứ không dịch ngược về kiến trúc cũ hơn), khi launch kernel trên RTX 3060 sẽ báo lỗi ngay tại runtime:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`), kèm cảnh báo thiết bị `sm_86` không tương thích với bản build PyTorch hiện tại.

# S1 · GPU Software & Hardware Stack

> **Lưu ý môi trường:** Máy laptop hiện tại (`Windows 11`, CPU 8 luồng) chỉ có GPU tích hợp **Intel(R) Iris(R) Xe Graphics**, không có GPU NVIDIA CUDA hay AMD ROCm. Theo `docs/setup.md`, hiện tạm sử dụng fixture dự phòng `fixtures/s1_example.json` (giữ nguyên `valid: false`, `fixture: true`, tham chiếu `Tesla T4`) để tiếp tục chạy S2 và S3. Khi có runtime GPU trên Google Colab (T4) / Kaggle, sẽ chạy `python run.py check env` để điền số liệu thật từ `results/env.json` và thay thế `results/s1.json`.

## 1. Chuỗi từ phần cứng đến framework (kiến trúc mục tiêu NVIDIA Tesla T4 trên Colab)

```text
[Phần cứng GPU]       NVIDIA Tesla T4 (kiến trúc Turing, Compute Capability 7.5 / sm_75, 16 GB GDDR6, Tensor Cores FP16/INT8)
        │
        ▼
[Kernel / OS Driver]  NVIDIA Display/Compute Driver (libcuda.so — cung cấp CUDA Driver API, quy định phiên bản CUDA tối đa hỗ trợ)
        │
        ▼
[CUDA Runtime & Libs] CUDA Toolkit Runtime (libcudart), cuDNN (tối ưu Conv/BN/ReLU), cuBLAS (GEMM / Tensor Core)
        │
        ▼
[Deep Learning Framework] PyTorch + torchvision (compile với CUDA cụ thể, ví dụ cu121/cu124, chứa PTX/SASS cho các kiến trúc sm_*)
        │
        ▼
[Ứng dụng Lab 17]     lab/s1/pipeline.py (ResNet-18 train + batched inference)
```

*(Trên laptop hiện tại: chỉ có CPU `AMD64` 8 cores + Intel Iris Xe, `torch: null`, chạy S2/S3 bằng Python `3.12.13` + `numpy 2.5.5` + `PyYAML 6.0.4`.)*

## 2. Trả lời hai câu hỏi về tương thích stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?
- **Lỗi gặp phải:** Khi khởi tạo CUDA context (ví dụ `torch.cuda.is_available()` trả `False` kèm cảnh báo, hoặc gọi `.to("cuda")` / `torch.cuda.init()`), chương trình báo `RuntimeError: The NVIDIA driver on your system is too old (found version ...)` hoặc lỗi CUDA error code `cudaErrorInsufficientDriver` (`CUDA driver version is insufficient for CUDA runtime version`).
- **Tầng xảy ra lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (đi kèm trong wheel PyTorch) và NVIDIA Driver (tầng OS/Kernel, `libcuda`)**. CUDA Runtime yêu cầu driver có phiên bản lớn hơn hoặc bằng phiên bản tối thiểu tương ứng (trừ khi dùng Forward Compatibility package trên hệ thống datacenter được hỗ trợ).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (ví dụ Tesla T4 `sm_75`) sẽ ra sao?
- **Hiện tượng:** `sm_90` là kiến trúc **Hopper** (H100), trong khi Tesla T4 là **Turing (`sm_75`)**. Nếu binary/image chỉ biên dịch mã máy SASS cho `sm_90` (không kèm SASS `sm_75` và không có PTX tương thích ngược cho `sm_75` — lưu ý PTX cũng chỉ tương thích tiến lên kiến trúc mới hơn, không lùi về kiến trúc cũ hơn), thì khi launch kernel trên T4 sẽ lỗi ngay tại runtime:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`), kèm cảnh báo `NVIDIA Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation`.

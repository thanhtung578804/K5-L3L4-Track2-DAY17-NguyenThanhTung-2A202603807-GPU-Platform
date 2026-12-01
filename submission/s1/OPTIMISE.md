# S1 · Nhật ký tối ưu pipeline GPU (`lab/s1/pipeline.py`)

> **Khai báo sử dụng fixture dự phòng (theo `docs/setup.md`):**
> Laptop hiện tại chỉ có Intel(R) Iris(R) Xe Graphics (không có NVIDIA/AMD GPU). Hiện tại `results/s1.json` là bản sao nguyên trạng của `fixtures/s1_example.json` (`valid: false`, `fixture: true`, `X_gpu_img_s: 2500.0`, `batch: 256`, `p50_ms: 95.0`, `p95_ms: 110.0`, `T_cold_s: 20.0`) và **không có số đo bịa đặt nào**. Chấp nhận điểm script S1 = 0 cho đến khi chạy benchmark thật trên Google Colab (T4 GPU) hoặc Kaggle và cập nhật lại `results/s1/*` + `results/s1.json`.

## Phân tích tĩnh các nút thắt trong `lab/s1/pipeline.py` (chuẩn bị trước khi chạy trên Colab T4)

Khi chạy `notebooks/s1_colab.ipynb` trên GPU thật (Tesla T4), trình tự đo — profile — sửa từng yếu tố theo đúng luật S1 sẽ gồm:

1. **`baseline`**:
   - Chạy `python run.py s1 profile --tag baseline` và `python run.py s1 bench --tag baseline`.
   - Các nút thắt dự kiến thấy trong profile:
     - `NUM_WORKERS = 0`, `BATCH_SIZE = 16`, `INFER_BATCH = 16`: batch quá nhỏ trên GPU 16 GB, CPU resize từng ảnh `PIL.Image.resize` trên main thread khiến GPU đói dữ liệu (data-starved).
     - `loss.item()` gọi ở mọi step: ép đồng bộ CPU–GPU mỗi batch.
     - Truyền tensor `float32` thay vì `uint8` + resize/normalize trên GPU; chưa dùng `pin_memory=True` và `non_blocking=True`.
     - Chưa dùng AMP (`torch.autocast("cuda", dtype=torch.float16)` + `GradScaler`) để tận dụng Tensor Cores trên T4.
2. **Kế hoạch các lượt tối ưu từng bước (mỗi lần 1 thay đổi + commit theo tag):**
   - `tag: batch256` — tăng `BATCH_SIZE` và `INFER_BATCH` lên 256 (tăng mức bão hòa GPU, giảm số lần sync).
   - `tag: gpu_preproc` — chuyển resize/normalize từ PIL trên CPU sang tensor `uint8` truyền qua PCIe + `pin_memory=True`, `non_blocking=True`, xử lý trên GPU; gom `losses` và giảm đồng bộ `.item()`.
   - `tag: amp_fp16` — bật `torch.autocast` FP16 + `GradScaler` khi train và `autocast` / `channels_last` khi inference để dùng Tensor Cores của T4.
   - `tag: workers8_bad` *(thay đổi không giúp ích để kiểm chứng)* — tăng `NUM_WORKERS = 8` trên Colab 2 vCPU, dự kiến gây overhead tạo process và context switching, làm chậm hơn hoặc không cải thiện so với `num_workers = 2`.

*(Sẽ điền bảng số đo thực tế trước/sau từ `python run.py s1 report` ngay sau khi hoàn tất chạy trên Colab T4.)*

# S2 · Phân tích Cụm Worker, Chia Dữ Liệu và Autoscaler

> Toàn bộ số đo chạy trên laptop cá nhân (`Windows 11`, CPU 8 luồng logic, Python `3.12.13`, start method `spawn`). Dữ liệu gốc tại [results/s2.json](../../results/s2.json).

---

## 1. Dự đoán trước khi đo vs Thực đo Matrix (`n = 8` workers)

File dự đoán [predictions.yaml](predictions.yaml) được lưu và commit ở `2f46c3e` **trước khi chạy `s2 matrix`** (commit đo `a097f5c`, kết quả [matrix.json](../../results/s2/matrix.json)):

| Workload | Mode | Dự đoán (`n=8`) | Thực đo (`n=8`) | Thời gian (s) | Đánh giá |
|---|---|---:|---:|---:|---|
| **W1** (`route_cost` — Python thuần) | `threads` | `1.0×` | **1.03×** | 2.49s | Khớp |
| **W1** (`route_cost`) | `processes` | `6.5×` | **1.89×** | 1.35s | **Đoán quá lạc quan** |
| **W1** (`route_cost`) | `async` | `1.0×` | **0.94×** | 2.73s | Khớp |
| **W2** (`checksum` — `hashlib.sha256` C) | `threads` | `1.5×` | **5.10×** | 0.34s | **Đoán sai bản chất** |
| **W2** (`checksum`) | `processes` | `6.0×` | **1.56×** | 1.11s | **Đoán quá lạc quan** |
| **W2** (`checksum`) | `async` | `1.0×` | **0.93×** | 1.87s | Khớp |
| **W3** (`remote_call` — IO 60 ms) | `threads` | `7.0×` | **8.19×** | 0.83s | Khớp xu hướng |
| **W3** (`remote_call`) | `processes` | `6.5×` | **4.74×** | 1.43s | **Đoán hơi cao** |
| **W3** (`remote_call`) | `async` | `7.5×` | **7.42×** | 0.92s | Khớp sát |

### Giải thích các ô đoán sai
1. **`W2 threads` (đoán `1.5×` vs đo `5.10×`):** Ban đầu nhầm tưởng `sha256` nặng CPU nên sẽ bị GIL chặn giống W1. Thực tế `hashlib.sha256` được viết bằng C và **chủ động nhả GIL** trong lúc băm từng khối 1 MB, nên 8 thread chạy song song thật sự trên các nhân CPU mà **không tốn chi phí khởi tạo process**, đạt `5.10×` (nhanh nhất trong 3 mode cho W2!).
2. **`W1 processes` (`6.5×` vs `1.89×`) và `W2 processes` (`6.0×` vs `1.56×`):** Dự đoán ban đầu lấy gần bằng 8 luồng logic nhưng bỏ qua 2 yếu tố thực tế trên Windows: (i) start method `spawn` phải khởi động 8 tiến trình Python mới, import lại module và pickle/truyền tham số qua IPC — tốn gần `~0.8–1.0 s` cố định trong khi tổng thời gian tuần tự chỉ `1.74–2.56 s`; (ii) laptop 8 luồng logic chỉ có 4 nhân vật lý (Hyper-Threading) và giới hạn nhiệt/điện nên tốc độ tối đa không thể gần 8×.
3. **`W3 processes` (`6.5×` vs `4.74×`):** Tương tự, dù chờ socket 60 ms được song song hóa, chi phí `spawn` 8 process trên Windows làm mất ~0.6 s so với `threads` (0.83 s) và `async` (0.92 s).

---

## 2. Đường cong Scaling W1 (`processes`) và định luật Amdahl

Đo từ [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`):

| Số process `n` | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| 1 | 3.06 | **1.00×** | 100% |
| 2 | 1.93 | **1.59×** | 79% |
| 4 | 1.47 | **2.09×** | 52% |
| 8 | 1.40 | **2.19×** | 27% |

- Fit bình phương tối thiểu theo định luật Amdahl \(S(n) = \frac{1}{s + (1-s)/n}\) cho **`s ≈ 0.353`** (~35.3% phần tuần tự hiệu dụng).
- **Ý nghĩa:** Với `s ≈ 0.353`, ngay cả khi tăng vô hạn số process trên cùng một batch ngắn này, trần lý thuyết chỉ đạt \(S_\infty = 1/s \approx 2.83\times\). Từ `n=4` lên `n=8` hiệu suất rơi từ 52% xuống 27% (chỉ nhanh thêm 0.07 s) vì chi phí cố định của `spawn` + pickle/IPC + cạnh tranh nhân vật lý chi phối. Do đó trong S3, tầng CPU Python (`route-postproc`) nên giữ worker pool sống lâu (long-lived processes) và scale ngang theo pod nhỏ thay vì spawn nhiều process cho từng đợt ngắn.

---

## 3. Chia dữ liệu (`shard.py`) và So sánh Autoscaler (`policy_cpu` vs `policy_queue`)

### Chia dữ liệu ([shard.json](../../results/s2/shard.json))
- **2 lỗi gốc đã sửa:** (1) `shard_key` lấy prefix kho (`HCM` chiếm 45% kiện) gây lệch tải nặng (`> 2×`); (2) `hash(key) % n` dùng `PYTHONHASHSEED` ngẫu nhiên theo từng process `spawn` làm kiện bị xử lý trùng hoặc bỏ sót.
- **Kết quả sau sửa** (dùng toàn bộ `parcel_id` + `hashlib.blake2b` tất định): **6,000/6,000 kiện xử lý đúng 1 lần**, `duplicates = 0`, `missing = 0`, phân bổ `1525 / 1447 / 1481 / 1547`, **`imbalance = 1.03×`** (≤ 1.25×).

### So sánh Policy A (`policy_cpu`) vs Policy B (`policy_queue`)
Chạy cùng trace `seed = 1424` (1,551 tasks) với `T_cold = 0.50 s` lấy từ [results/s1.json](../../results/s1.json) thật ([autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)):

| Chỉ số (`seed=1424`, `T_cold=0.5s`) | Policy A: `cpu` (HPA mặc định) | Policy B: `queue` (tự viết) | Nhận xét |
|---|---:|---:|---|
| `p95_wait_s` | `114.0 s` | **`0.0 s`** | Giảm hoàn toàn độ trễ chờ |
| `slo_violation_rate` (> 2s) | `90.7%` | **`0.0%`** | Đạt 100% SLO |
| `worker_seconds` | `196.0` | `395.0` | Tốn gấp ~2× worker-giây |
| `late_task_seconds` | `81,815.0` | **`0.0`** | Không còn tồn đọng |
| **Tổng chi phí (`cost`)** | **`16,559.0`** | **`395.0`** | **Rẻ hơn 41.9×** |
| `scale_changes` | `0` | `9` | `cpu` không bao giờ scale |

*(Khi kiểm tra với `T_cold = 20.0 s` — trường hợp cold start nặng như Kubernetes pod — `policy_cpu` vẫn giữ `p95_wait = 114.0 s`, `cost = 16,559.0`, trong khi `policy_queue` giữ `p95_wait = 8.0 s`, `cost = 1,429.8` — rẻ hơn 11.6×; trên toàn bộ 6 kịch bản seed/cold-start công khai của grader (`T_cold = 10 s` và `40 s`), chi phí của `policy_queue` đạt **`0.72× – 0.99×`** so với policy tham chiếu.)*

- **Vì sao `policy_cpu` thất bại hoàn toàn?** Tác vụ phục vụ model qua mạng là IO-bound: ngay cả khi 1 worker bận 100% và hàng đợi phình tới 956 task, mức sử dụng CPU chỉ đạt tối đa **15%** — thấp xa ngưỡng mục tiêu 60% của HPA, nên `policy_cpu` đứng yên ở 1 worker suốt phiên. Ngược lại, `policy_queue` ước lượng tốc độ đến (`running + Δwaiting/Δt`), tính thêm phần xả backlog theo `cold_s`, tính gộp worker `starting` để tránh mở thừa và dùng cửa sổ ổn định trước khi scale-down worker `ready` để tránh lặp cold start.

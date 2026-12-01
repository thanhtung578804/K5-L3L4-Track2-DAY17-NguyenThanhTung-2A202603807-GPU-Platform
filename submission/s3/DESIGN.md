# S3 · Thiết kế Scale 100×: LogiX-VN Parcel Vision Sorting

> Mọi con số dưới đây khớp 1-1 với [design.yaml](design.yaml), dẫn chiếu số đo thực tế từ [results/s1.json](../../results/s1.json) và [results/s2.json](../../results/s2.json).

---

## 1. Ứng dụng và tải

- **Người dùng & mục tiêu:** Hệ thống camera thị giác máy tính tại **100 trạm phân loại kiện hàng LogiX-VN** (mở rộng **100×** từ 1 trạm thử nghiệm). Khi kiện hàng chạy qua băng chuyền, camera chụp vùng ảnh crop `64×64` gửi kèm metadata (`parcel_id`, mã trạm) để phân loại nhóm hàng/kích cỡ và kích hoạt cần gạt khí nén đẩy vào đúng máng chia tuyến.
- **Đường đi của 1 request:**
  `Camera Edge` → `ingest-gateway` (HTTP/gRPC async, xác thực & đẩy hàng đợi) → `vision-inference` (ResNet-18 FP16 + GPU preprocessing) → `route-postproc` (tính lại tuyến động cho 40% kiện đặc biệt/quá tải) → `PLC băng chuyền`.
- **Giả định tải & lý do:**
  - Mỗi trạm có 2 băng chuyền tốc độ cao, giờ cao điểm đạt ~35 kiện/s/trạm → mở rộng 100 trạm cho **`λ_peak = 3,500 req/s`**.
  - Lưu lượng logistics tập trung mạnh vào khung 19:00–22:00 (và ngày sale) → **`peak_to_avg = 5`** (trung bình ngày `700 req/s`, tương đương `60.48 triệu` kiện/ngày).
  - Khoảng cách từ camera đến cần gạt khí nén chỉ cho phép tổng thời gian phản hồi **`SLO p95 ≤ 150 ms`**; quá ngưỡng này kiện buộc phải đi vào máng fallback thủ công.
  - *Kịch bản nếu giả định sai (tải tăng gấp 2 lên 7,000 req/s):* KEDA nâng trần `maxReplicaCount` của `vision-inference` lên 10 GPU (hoặc tăng dynamic batch từ 32 → 64 để đẩy throughput lên ~2,200 img/s/GPU, chấp nhận p95 tăng thêm ~15 ms nhưng vẫn dưới 150 ms).

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

| Tầng | Bản chất | Bằng chứng từ S1 & S2 |
|---|---|---|
| `ingest-gateway` | **IO-bound** | Trong S2 ([matrix.json](../../results/s2/matrix.json)), tác vụ IO-bound (`w3_remote_call`) đạt **`7.42×` với `async`** và **`8.19×` với `threads`** trên 8 worker → chỉ cần async I/O nhẹ, không cần GPU hay nhiều process. |
| `vision-inference` | **GPU-bound** (sau khi khử data-bound) | Trong S1 ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), [s1.json](../../results/s1.json)), baseline bị CPU PIL resize chặn `30.3 ms/step`; sau khi chuyển resize/normalize lên GPU + AMP FP16 (`amp_fp16`), 1 GPU RTX 3060 đạt **`17,388 img/s`** (`18.50×`, `p95 = 11.40 ms`, `T_cold = 0.50 s`). Ở production dùng dynamic batch nhỏ (batch=32) + overhead gRPC/Triton nên giữ bảo thủ `X = 1,200 req/s/GPU`. |
| `route-postproc` | **CPU-bound** (Python logic) | Trong S2 ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json)), logic Python thuần (`w1_route_cost`) bị GIL chặn ở threads (`1.03×`), còn `processes` chịu định luật Amdahl với **`s ≈ 0.353`** (`n=8` chỉ đạt `2.19×`, hiệu suất 27%). Do đó phải scale ngang bằng nhiều pod nhỏ và shard bằng `blake2b(parcel_id)` (imbalance **`1.03×`** trong [shard.json](../../results/s2/shard.json)) thay vì tăng process trong 1 pod. |

---

## 3. Sizing

Công thức cho từng tầng:
$$\text{replicas\_peak} = \left\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = \lambda_{\text{tier}} \cdot W$$

| Tầng | `share` | `λ_tier` (rps) | `X` (rps/rep) | `ρ` | `replicas_peak` | `replicas_min` | `W` (s) | `L = λW` | `T_cold` (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ingest-gateway` | 1.0 | 3,500 | 1,000 | 0.70 | **5** (`⌈5.00⌉`) | 2 | 0.015 | **52.5** | 5.0 |
| `vision-inference` | 1.0 | 3,500 | 1,200 | 0.70 | **5** (`⌈4.17⌉`) | 2 | 0.035 | **122.5** | 15.0 |
| `route-postproc` | 0.4 | 1,400 | 400 | 0.70 | **5** (`⌈5.00⌉`) | 2 | 0.020 | **28.0** | 6.0 |

- **Tổng độ trễ kỳ vọng (p95):** `15 ms` (gateway) + `35 ms` (dynamic batch + GPU inference) + `20 ms` (postproc) + `~15 ms` (network/queue) ≈ **`85 ms < 150 ms` SLO** (dư biên an toàn 65 ms).
- **Headroom khi cold start (`λ · T_cold`):**
  - Ở S1 local, load weights + 1 batch warmup mất `T_cold = 0.50 s`, nhưng trên Kubernetes production cần tính thêm thời gian schedule pod + khởi động container + kéo weights + cuDNN warmup nên dự trù `T_cold = 15.0 s`.
  - Lượng request đổ vào trong 1 lần cold start ở peak: `λ · T_cold = 3,500 × 15 = 52,500` requests. Nhờ giữ sẵn `replicas_min = 2` (gánh sẵn `2,400 rps`), phần dư cần đệm trong Redis Streams khi tăng tốc từ min lên peak là `(3,500 − 2,400) × 15 = 16,500` requests (~165 MB RAM cho ảnh `64×64` JPEG).

---

## 4. Kiến trúc

```mermaid
flowchart LR
  CAM["100 Trạm Camera<br/>(peak 3,500 rps)"] --> GW["ingest-gateway<br/>Deployment · async IO<br/>2→5 pods (concurrency)"]
  GW --> Q1[("Redis Streams<br/>vision-queue")]
  Q1 --> INF["vision-inference<br/>InferenceService · NVIDIA L4<br/>2→5 pods (KEDA queue_depth)"]
  INF -->|60% tuyến tĩnh| PLC["PLC Băng chuyền<br/>(SLO p95 ≤ 150 ms)"]
  INF -->|40% tuyến động| Q2[("Redis Streams<br/>route-queue · blake2b shard")]
  Q2 --> POST["route-postproc<br/>Deployment · CPU<br/>2→5 pods (queue_depth)"]
  POST --> PLC
```

- **Vì sao KHÔNG scale `vision-inference` bằng CPU?**
  Kết quả S2 ([s2.json](../../results/s2.json)) chứng minh rõ: khi worker chờ IO/GPU, CPU chỉ quanh ~15% (thấp xa ngưỡng HPA 60%), khiến `policy_cpu` **không bao giờ scale** và đẩy `p95_wait` lên **`114.0 s`**. Trong khi đó, `policy_queue` scale theo độ dài hàng đợi giúp `p95_wait` giảm về **`0.0 s`** (với `T_cold = 0.5 s` thực tế từ S1; và chỉ `8.0 s` ngay cả khi `T_cold = 20 s`). Vì vậy `vision-inference` và `route-postproc` bắt buộc scale theo **`queue_depth`** qua KEDA, kèm `cooldownPeriod: 30s` để tránh scale-down vội gây lặp cold start.

---

## 5. GPU: loại, số lượng, chia sẻ và quota

- **Loại & số lượng:** **NVIDIA L4 (24 GB VRAM, Ada Lovelace)**, tối thiểu **2 GPU** (`replicas_min = 2`), tối đa **5 GPU** (`replicas_peak = 5`), mỗi replica **1 GPU nguyên (`dedicated`)**.
- **Vì sao chọn `dedicated` thay vì time-slicing / MPS / MIG?**
  - L4 không hỗ trợ MIG; time-slicing chia sẻ theo lát cắt thời gian làm tăng tail latency `p95/p99` khó kiểm soát trước SLO cứng `150 ms`.
  - ResNet-18 FP16 batch 32–256 chỉ tốn < 1.5 GB VRAM nhưng cần GPU compute ổn định không nhiễu hàng xóm (noisy neighbor), nên 1 GPU dedicated/replica là lựa chọn an toàn nhất về SLO.
- **Quota giữa các team (Kueue):** Cluster có tổng 8 GPU L4 chia thành 2 `LocalQueue` dùng chung `ClusterQueue`:
  - `sorting-prod` (ưu tiên cao, đảm bảo 5 GPU nominal quota, được phép preempt job batch).
  - `rd-training` (ưu tiên thấp, 3 GPU nominal quota, được mượn tối đa 3 GPU nhàn rỗi của `sorting-prod` vào giờ thấp điểm 00:00–17:00 và bị thu hồi tự động trước khung giờ cao điểm).

---

## 6. Manifest Kubernetes

Đặt tại [submission/s3/manifests/](manifests/):
1. [01-vision-inference-deployment.yaml](manifests/01-vision-inference-deployment.yaml): `Deployment` + `Service` cho `vision-inference` (`nvidia.com/gpu: 1`, `readinessProbe` `/ready` chỉ trả 200 sau khi nạp weights FP16 + chạy 1 batch warmup xong, `startupProbe`, `livenessProbe`).
2. [02-keda-scaledobject.yaml](manifests/02-keda-scaledobject.yaml): KEDA `ScaledObject` scale theo `redis-streams` `queue_depth` (`minReplicaCount: 2`, `maxReplicaCount: 5`, `cooldownPeriod: 30`).
3. [03-pdb-and-kueue.yaml](manifests/03-pdb-and-kueue.yaml): `PodDisruptionBudget` (`minAvailable: 1`) + `ClusterQueue` / `LocalQueue` (Kueue) cho bài toán chia sẻ GPU giữa production và R&D.

---

## 7. Khi nó hỏng (3 tình huống đặc thù)

1. **Pod GPU ở trạng thái `Running` nhưng chưa nạp xong model / cuDNN warmup:**
   - *Phát hiện:* `readinessProbe` `/ready` fail; hoặc `inference_p95_latency_ms > 100 ms` / tỷ lệ `5xx` tăng đột biến trên pod mới tạo.
   - *Phản ứng:* Kubernetes không gửi traffic vào pod cho đến khi `/ready` pass sau batch warmup; duy trì `replicas_min = 2` làm warm pool; cảnh báo on-call nếu pod ở trạng thái `NotReady > 30 s`.
2. **Đột biến lưu lượng giờ vàng 19:00 nhanh hơn `T_cold = 15 s` làm hàng đợi vượt SLO 150 ms:**
   - *Phát hiện:* `redis_stream_queue_depth > 500` hoặc `queue_oldest_message_age_ms > 80 ms`.
   - *Phản ứng:* KEDA kích hoạt scale-up lập tức lên tối đa 5 replica; tạm tắt luồng ghi ảnh audit độ phân giải cao để giải phóng băng thông; các kiện đã quá `120 ms` được đánh dấu chuyển thẳng sang máng fallback thủ công thay vì làm nghẽn các kiện phía sau.
3. **Lệch tải theo kho (ví dụ kho HCM chiếm 45% lưu lượng) làm nóng cục bộ 1 worker `route-postproc`:**
   - *Phát hiện:* `max(worker_rps) / mean(worker_rps) > 1.25` hoặc độ trễ consumer lag lệch mạnh giữa các pod.
   - *Phản ứng:* Ép shard theo hàm băm tất định `blake2b(parcel_id)` (đã chứng minh đạt imbalance `1.03×` ở S2) thay vì shard theo mã kho, kết hợp tự động rebalance partition trong consumer group.

---

## 8. Chi phí và phương án rẻ hơn

- **Đơn giá tham khảo:** NVIDIA L4 cloud on-demand `~$0.80 / GPU-giờ`.
- **GPU-giờ/ngày:**
  - Mức tối thiểu (2 GPU × 24h): **`48.0 GPU-giờ/ngày`** (`$38.40/ngày`).
  - Mức peak cả ngày (5 GPU × 24h): **`120.0 GPU-giờ/ngày`** (`$96.00/ngày`).
  - Thực tế có autoscale (4h peak × 5 GPU + 20h off-peak × 2 GPU): **`60.0 GPU-giờ/ngày`** (`$48.00/ngày`).
- **Chi phí trên 1,000 request:** với `60.48 triệu` request/ngày → `48.00 / 60,480` ≈ **`$0.0008 / 1,000 request`** (chưa đến 0.1 cent cho 1,000 kiện hàng).
- **Phương án rẻ hơn & cái giá phải trả:**
  - *Phương án B:* Dùng **2 GPU L4 bật NVIDIA MPS** (hoặc chuyển sang **ONNX Runtime / TensorRT INT8** trên **2 GPU T4 Spot** giá `~$0.18/GPU-giờ`), giảm chi phí GPU xuống còn **`~$8.6–$15/ngày`** (tiết kiệm ~70–80%).
  - *Cái giá phải trả:* Spot instance có nguy cơ bị thu hồi đột ngột (cần chịu thêm rủi ro mất node và tăng `p99` khi failover), còn INT8 quantization yêu cầu quy trình hiệu chuẩn (calibration) định kỳ để đảm bảo độ chính xác phân loại không rơi xuống dưới 98%, và MPS làm mất cách ly lỗi giữa các tiến trình chung GPU.

# Thiết kế hệ thống AI ở quy mô 100× · S3

## 1. Ứng dụng và tải (Application & Load)

- **Ứng dụng:** **LogiX-VN Automated Parcel Vision Sorter** — hệ thống phân loại ảnh kiện hàng theo thời gian thực để điều khiển cần gạt (diverter chute) trên băng chuyền tại **50 trạm trung chuyển khu vực** (mỗi trạm 2 dây chuyền = 100 dây chuyền, mở rộng **100×** từ 1 dây chuyền thử nghiệm).
- **Đường đi của 1 request:** Camera chụp 4 góc kiện hàng (4 ảnh `uint8` 32×32/64×64) → `ingress-api` (xác thực, đẩy vào hàng đợi NATS/Redis) → `preprocess-workers` (tách metadata, kiểm tra kích thước/định dạng, định tuyến) → `gpu-classifier` (gom dynamic batch 32–64 ảnh, resize + normalize trên GPU, suy luận ResNet-18 FP16 `channels_last`) → trả nhãn phân loại về bộ điều khiển băng chuyền.
- **Giả định tải & nguồn gốc:**
  - 1 dây chuyền thử nghiệm xử lý tối đa 30 kiện/giây (30 camera × 1 kiện/giây). Ở quy mô 100×: **$\lambda_{\text{peak}} = 3{,}000\text{ req/s}$**.
  - **Peak-to-average = 4.0×** (lưu lượng trung bình ngày $\lambda_{\text{avg}} = 750\text{ req/s}$, cao điểm 18:00–22:00 khi các sàn TMĐT chốt đơn).
  - **SLO:** $p_{95} \le 200\text{ ms}$ (kiện hàng di chuyển trên băng chuyền với tốc độ ~1.5 m/s, cần có quyết định trước khi tới cần gạt sau ~30 cm).
  - *Kịch bản thay thế nếu giả định sai:* Nếu đỉnh tăng lên 2× (6,000 req/s), tầng `gpu-classifier` tăng `maxReplicas` lên 6 T4 và giảm `load_share` bằng cách chỉ gửi 2 góc camera chính thay vì 4 góc.

## 2. Nút thắt & Liên kết số đo từ S1 và S2

| Tầng | Loại giới hạn | Bằng chứng từ S1 / S2 |
|---|---|---|
| `ingress-api` | **IO-bound** | Từ S2 (`w3`): `threads` (7.88×) và `async` (7.10×) mở rộng gần tuyến tính cho tác vụ chờ mạng; dùng `asyncio` giúp một pod xử lý ~800 req/s với ít RAM. |
| `preprocess-workers` | **CPU-bound** | Từ S2 (`scale_w1_processes`): code Python thuần có hệ số tuần tự Amdahl $s \approx 0.14$ (hiệu suất giảm còn 50% ở $n=8$ process). Do đó mỗi pod chỉ chạy **4 worker process** (hiệu suất 70%) rồi scale ngang theo số pod. |
| `gpu-classifier` | **GPU-bound** | Từ S1 (`channels_last`): 1 Tesla T4 đạt **$X_{\text{gpu}} = 24{,}215.66\text{ img/s}$** ở batch 256 (`p95 = 7.94 ms`), với cold start nạp model **$T_{\text{cold}} = 0.348\text{ s}$** (thay vì 14.89 s nếu dùng `torch.compile`). |

## 3. Sizing (Little's Law & Công thức Replica)

Với 4 ảnh/kiện hàng và giới hạn dynamic batch 32–64 (chờ gom batch tối đa 10 ms để giữ tổng SLO 200 ms), năng lực bền vững của 1 GPU T4 là **$X = 1{,}500\text{ req/s}$** (= 6,000 img/s, ~25% mức đỉnh batch-256 ở S1).

| Tầng | $\lambda \cdot \text{share}$ | $X$ (req/s) | $\rho$ | $\text{replicas}_{\text{peak}} = \lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \rceil$ | `min` | $W$ (s) | $L = \lambda W$ | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ingress-api` | 3,000 | 800 | 0.70 | **6** | 2 | 0.015 | **45.0** | $3{,}000 \times 2.0 = 6{,}000$ |
| `preprocess-workers` | 3,000 | 500 | 0.75 | **8** | 2 | 0.012 | **36.0** | $3{,}000 \times 3.0 = 9{,}000$ |
| `gpu-classifier` | 3,000 | 1,500 | 0.70 | **3** | 2 | 0.025 | **75.0** | $3{,}000 \times 0.35 = 1{,}050$ |

Tổng độ trễ kỳ vọng qua 3 tầng: $15 + 12 + 25 = 52\text{ ms} \ll 200\text{ ms}$ SLO (còn 148 ms dự phòng cho mạng giữa trạm và cụm trung tâm).

## 4. Kiến trúc & Cơ chế Scale

```mermaid
flowchart LR
  Cam["100 Camera Lines\n(peak 3,000 req/s)"] --> Ing["ingress-api\n(Deployment · asyncio\n2..6 pods · concurrency)"]
  Ing --> Q["NATS / Redis Queue\n(queue_depth)"]
  Q --> Pre["preprocess-workers\n(Deployment · 4 procs/pod\n2..8 pods · queue_depth)"]
  Pre --> GPU["gpu-classifier\n(Deployment · T4 FP16 NHWC\n2..3 pods · queue_depth)"]
  GPU --> Chute["Conveyor Diverter\n(SLO p95 <= 200 ms)"]
```

- **Tín hiệu scale:** Dùng `queue_depth` (KEDA) cho `preprocess-workers` và `gpu-classifier`, **không dùng CPU HPA**. Lý do từ S2: với tác vụ IO/GPU-wait, CPU của worker chỉ ~15% ngay cả khi hàng đợi đầy (`policy_cpu` để `p95_wait = 227 s` và 97.2% vi phạm SLO, trong khi `policy_queue` giữ `p95_wait = 2 s` và 0% vi phạm SLO).

## 5. Chiến lược GPU & Chia sẻ tài nguyên (Kueue)

- **Loại & số lượng GPU:** **NVIDIA Tesla T4 (16 GB VRAM)** — 2 GPU tối thiểu (HA across 2 AZs), 3 GPU ở peak.
- **Chế độ chia sẻ:** Chọn **Dedicated GPU (1 T4 / pod)** cho `gpu-classifier` ở giờ cao điểm để đảm bảo tail-latency `p95 <= 200 ms` không bị nhiễu bởi tiến trình khác (so với time-slicing gây jitter). Vào ban đêm (off-peak), các team batch training/re-train dùng chung cluster qua **Kueue** (`ClusterQueue` với `nominalQuota = 3 T4`, ưu tiên `PriorityClass` cao cho production inference và cho phép preemption các job batch khi lưu lượng tăng).

## 6. Manifests Kubernetes

Xem 4 file YAML trong [`submission/s3/manifests/`](manifests/):
1. [`01-gpu-classifier.yaml`](manifests/01-gpu-classifier.yaml): `Deployment` yêu cầu `nvidia.com/gpu: 1` (số nguyên), `readinessProbe` kiểm tra `/readyz` (chỉ pass sau khi load weights FP16 `channels_last` và chạy 1 warmup batch).
2. [`02-preprocess-workers.yaml`](manifests/02-preprocess-workers.yaml): `Deployment` + `Service` cho tầng CPU tiền xử lý.
3. [`03-autoscaling-keda.yaml`](manifests/03-autoscaling-keda.yaml): KEDA `ScaledObject` theo `queue_depth` (với `cooldownPeriod: 30` tương ứng S2) và `PodDisruptionBudget`.
4. [`04-kueue-quota.yaml`](manifests/04-kueue-quota.yaml): `ResourceFlavor`, `ClusterQueue` và `LocalQueue` quản lý quota GPU giữa team production và team R&D.

## 7. Khi hệ thống hỏng (Failure Modes)

1. **Đột biến lưu lượng vượt 3,000 req/s giờ chốt đơn:** Phát hiện qua `queue_depth > 200` hoặc `p95_end_to_end_ms > 150 ms` trong 10 s → KEDA scale `gpu-classifier` theo hàng đợi; `ingress-api` tạm tắt audit log phụ và giảm batch-wait tối đa xuống 5 ms.
2. **Ảnh camera hỏng / payload quá lớn làm treo `preprocess-workers`:** Phát hiện qua tăng `preprocess_decode_errors_total` hoặc pod `CrashLoopBackOff` → `ingress-api` kiểm tra magic bytes & giới hạn 512 KB ngay tại biên, đẩy frame lỗi sang Dead-Letter Queue và trả mã phân loại thủ công cho cần gạt.
3. **Lỗi GPU Xid/ECC hoặc OOM trên node T4:** Phát hiện qua `DCGM_FI_DEV_XID_ERRORS > 0` hoặc `readinessProbe` `/readyz` thất bại → Kubernetes ngắt pod khỏi Service ngay lập tức, `PodDisruptionBudget` giữ tối thiểu 1 replica hoạt động và reschedule sang node khác.
4. **Cold start tăng vọt nếu dùng nhầm cấu hình compile:** Phát hiện qua `pod_ready_duration_seconds > 5 s` → Bắt buộc dùng weights FP16 `channels_last` pre-warmed (`T_cold = 0.348 s` từ S1) từ cache NVMe cục bộ thay vì `torch.compile` (`14.89 s`).

## 8. Chi phí & Phương án rẻ hơn

- **Đơn giá tham chiếu:** AWS `g4dn.xlarge` (1× Tesla T4) ~**\$0.526 / GPU-giờ**.
- **GPU-giờ/ngày:**
  - Tối thiểu (2 T4 chạy 24h để đảm bảo HA): `2 × 24 = 48.0 GPU-giờ/ngày` (\$25.25/ngày).
  - Thực tế có đỉnh (18h chạy 2 T4 + 6h cao điểm chạy 3 T4): `2×18 + 3×6 = 54.0 GPU-giờ/ngày` (\$28.40/ngày).
- **Chi phí trên 1,000 request:** Với lưu lượng trung bình 750 req/s (= 64.8 triệu req/ngày): $\$28.404 / 64{,}800 \approx \mathbf{\$0.00044}$ / 1,000 requests.
- **Phương án rẻ hơn & đánh đổi:** Dùng **Spot GPU instances** (~giảm 65–70% giá, còn ~\$0.16/GPU-giờ → ~\$0.00013/1k req) cho replica thứ 3 (chỉ bật ở giờ cao điểm) trong khi giữ 2 replica nền trên On-Demand/Reserved. *Cái giá phải trả:* Spot instance có thể bị thu hồi với thông báo trước 2 phút; nếu bị thu hồi đúng lúc cao điểm và không kịp khởi tạo node mới, độ trễ $p_{95}$ sẽ tăng tạm thời cho tới khi fallback giảm số góc camera từ 4 xuống 2.

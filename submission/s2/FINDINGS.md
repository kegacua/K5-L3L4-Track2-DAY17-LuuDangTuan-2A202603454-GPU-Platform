# Phân tích cụm worker & Autoscaler · S2

Môi trường đo trên laptop: Windows 10, AMD64, **16 CPU cores**, Python `3.11.0`, `spawn` start method ([`results/local.json`](../../results/local.json)).
Tổng hợp kết quả chính nằm tại [`results/s2.json`](../../results/s2.json).

## 1. Dự đoán vs Số đo (`n_workers = 8`)

Dự đoán được lưu trước khi đo tại [`submission/s2/predictions.yaml`](predictions.yaml) (`predictions_mtime < matrix.time` trong [`results/s2/matrix.json`](../../results/s2/matrix.json)).

| Workload | Mode | Dự đoán | Đo thực tế | Thời gian (s) | Sai khác & Giải thích |
|---|---|---:|---:|---:|---|
| **W1** (Pure Python CPU) | `threads` | 0.90× | **1.00×** | 8.17 s | Khớp: GIL tuần tự hóa bytecode Python nên 8 threads không nhanh hơn sequential (8.20 s). |
| **W1** (Pure Python CPU) | `processes` | 5.50× | **3.16×** | 2.60 s | **Đoán cao hơn thực tế:** Đúng là `processes` vượt qua GIL, nhưng với 16 task nhỏ (8.20 s tuần tự), chi phí `spawn` 8 process mới trên Windows + import lại module + pickle + turbo-boost đa nhân làm tốc độ đạt 3.16× thay vì 5.5×. |
| **W1** (Pure Python CPU) | `async` | 1.00× | **0.98×** | 8.39 s | Khớp: event loop chạy đơn luồng, không có `await` IO nên không song song được. |
| **W2** (`sha256` C lib) | `threads` | 6.00× | **7.36×** | 0.54 s | **Đoán thấp hơn một chút:** `hashlib.sha256` nhả GIL trong C trên từng block 1 MB, và threads dùng chung bộ nhớ không tốn phí `spawn` nên đạt gần tuyến tính 7.36× trên 8 workers. |
| **W2** (`sha256` C lib) | `processes` | 5.00× | **2.62×** | 1.52 s | **Đoán cao hơn thực tế:** Tổng thời gian tuần tự chỉ 3.99 s; chi phí khởi tạo 8 process theo `spawn` trên Windows (~1.0 s) chiếm phần lớn thời gian nên speedup giảm xuống 2.62×. |
| **W2** (`sha256` C lib) | `async` | 1.00× | **0.99×** | 4.01 s | Khớp: gọi hàm C đồng bộ bên trong coroutine vẫn chặn event loop. |
| **W3** (IO 60 ms local) | `threads` | 7.50× | **7.88×** | 0.85 s | Khớp: chờ socket IO nhả GIL, 8 threads gối đầu 96 request đạt gần lý tưởng 8× (7.88×). |
| **W3** (IO 60 ms local) | `processes` | 7.00× | **3.22×** | 2.08 s | **Đoán cao hơn thực tế:** Thời gian chạy thực chỉ ~0.85 s, nhưng `spawn` 8 process trên Windows tốn ~1.2 s cố định nên kéo speedup từ ~8× xuống 3.22×. |
| **W3** (IO 60 ms local) | `async` | 7.80× | **7.10×** | 0.94 s | Khớp xu hướng: `asyncio.Semaphore(8)` chạy 8 kết nối đồng thời trong 1 thread không tốn phí `spawn` (~0.94 s). |

## 2. Đường cong Scaling W1 & Định luật Amdahl

Đo từ [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json):

| `n` (processes) | Thời gian (s) | Speedup `S(n)` | Hiệu suất `S(n)/n` | `s` ước lượng từ `S(n)` |
|---:|---:|---:|---:|---:|
| 1 | 9.47 s | 1.00× | 100% | — |
| 2 | 5.37 s | 1.76× | 88% | 0.134 |
| 4 | 3.39 s | 2.80× | 70% | 0.143 |
| 8 | 2.38 s | 3.98× | 50% | 0.144 |

Theo định luật Amdahl $S(n) = \frac{1}{s + (1-s)/n}$, giải ra $s = \frac{1/S(n) - 1/n}{1 - 1/n}$ cho thấy phần tuần tự cố định **`s ≈ 0.14` (14%)**.
Phần 14% không song song được đến từ: chi phí khởi tạo process theo `spawn`, import lại Python/module trong mỗi worker, pickle/unpickle tham số và thu thập kết quả về process chính. Với `s ≈ 0.14`, giới hạn tăng tốc lý thuyết tối đa khi $n \to \infty$ là $1/s \approx 7.0\times$.

## 3. Chia dữ liệu (`shard.py`)

Từ [`results/s2/shard.json`](../../results/s2/shard.json):
- **Hai lỗi ban đầu:** (1) `hash(key)` bị random hóa theo `PYTHONHASHSEED` riêng của từng process khi `spawn`, gây trùng và sót kiện hàng; (2) `shard_key` chỉ lấy mã kho (`HCM`, ...) khiến phần lớn hàng dồn vào một worker.
- **Sau khi sửa** (`shard_key` giữ nguyên `parcel_id`, `shard_of` dùng `zlib.crc32`): **6,000/6,000** kiện xử lý đúng 1 lần, **0** trùng, **0** sót, `imbalance = 1.02×` (≤ 1.25×).

## 4. So sánh Autoscaler: Policy A (`policy_cpu`) vs Policy B (`policy_queue`)

Dữ liệu chạy trên trace `seed=1894` với `T_cold = 0.348 s` (từ [`results/s1.json`](../../results/s1.json)):

| Chỉ số | Policy A (`policy_cpu`) | Policy B (`policy_queue`) | Nhận xét |
|---|---:|---:|---|
| `p95_wait_s` | **227.0 s** | **2.0 s** | `policy_queue` đạt đúng SLO 2 s |
| `slo_violation_rate` | **97.2%** | **0.0%** | Giảm từ 97.2% vi phạm về 0% |
| `worker_seconds` | 312.0 | 645.0 | Dùng thêm worker khi có burst |
| `late_task_seconds` | 281,842.0 | **0.0** | Triệt tiêu hoàn toàn hàng đợi trễ |
| **Tổng chi phí (`cost`)** | **56,680.4** | **645.0** | **Thấp hơn 87.9×** |
| `scale_changes` | 0 | 8 | Chủ động scale theo hàng đợi |

- **Vì sao Policy A (`policy_cpu`) thất bại:** Worker xử lý tác vụ IO-bound nên ngay cả khi bận 100%, CPU chỉ đạt **15%** (`CPU_PER_BUSY = 0.15`), thấp hơn nhiều ngưỡng mục tiêu `60%` của HPA. Vì vậy `policy_cpu` không bao giờ scale up, để hàng đợi dồn lên gần 1,900 tác vụ.
- **Cách Policy B (`policy_queue`) giải quyết:** Tính số worker cần thiết từ lượng việc đang chờ chia cho năng lực xử lý trong một chu kỳ quyết định (`waiting / (capacity * DECIDE_EVERY)`), cộng thêm tốc độ đang phục vụ và xu hướng tăng hàng đợi; tính đến `starting` workers để tránh đếm thiếu/đếm trùng khi `cold_s` lớn, và dùng cửa sổ cooldown (`max(20s, min(40s, cold_s))`) để không scale down quá sớm rồi lại phải trả phí cold start. Trên 6 cặp `(seed, cold_s)` công khai của grader (`T_cold = 10 s` và `40 s`), `policy_queue` đạt tỷ lệ chi phí `0.76×–1.05×` so với policy tham chiếu (đều ≤ 1.25×).

## 5. Bonus Stretch · `torch.distributed` (Gloo CPU all-reduce)

Script: [`submission/s2/gloo_allreduce.py`](gloo_allreduce.py) · Kết quả: [`results/s2/gloo_allreduce.json`](../../results/s2/gloo_allreduce.json).
Thử nghiệm `dist.all_reduce` trên tensor `float32` kích thước $S = 64\text{ MiB}$ (`16,777,216` phần tử) qua loopback TCP (`127.0.0.1`) với backend `gloo` (2 và 4 process):

| $N$ (processes) | Thời gian median (ms) | Hệ số Ring $\frac{2(N-1)}{N}$ | Băng thông hiệu dụng $B = \frac{2(N-1)}{N} \cdot \frac{S}{t}$ |
|---:|---:|---:|---:|
| 2 | 422.45 ms | 1.00 | 0.16 GB/s |
| 4 | 345.13 ms | 1.50 | 0.29 GB/s |

Ở $N=4$, hệ số truyền dữ liệu của thuật toán ring all-reduce tăng $1.5\times$ so với $N=2$, nhưng băng thông hiệu dụng tổng hợp tăng lên $0.29\text{ GB/s}$ nhờ các bước chia nhỏ chunk chạy song song trên nhiều kết nối loopback.

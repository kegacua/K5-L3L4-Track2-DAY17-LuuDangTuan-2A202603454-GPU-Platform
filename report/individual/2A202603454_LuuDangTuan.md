# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Lưu Đăng Tuấn
- **MSSV:** `2A202603454`
- **Lớp:** K5 · L3/L4 · Track 2
- **Ngày học Day17 theo lịch lớp:** Day17 (01/12/2026)
- **Môi trường S1 (GPU):** Kaggle NVIDIA Tesla T4 (15,360 MiB, `sm_75`), Driver `580.178.04`, CUDA `13.0`, cuDNN `92700`, Python `3.13.16`, PyTorch `2.11.0+cu130` ([`results/env.json`](../../results/env.json)).
- **Môi trường S2/S3 (Laptop):** Windows 10 AMD64, 16 CPU cores, Python `3.11.0`, PyTorch `2.7.0+cpu`, start method `spawn` ([`results/local.json`](../../results/local.json)).
- **Nguồn S1:** Số đo **GPU thật trên Kaggle Tesla T4** (không dùng fixture dự phòng).

## 2. Tóm tắt cách làm

Bài lab đi xuyên suốt từ một GPU đơn lẻ đến cụm đa tiến trình và thiết kế hệ thống quy mô 100×:
1. **S1 (Một GPU):** Profile baseline ResNet-18 trên T4 để định vị nút thắt (data wait 6.74 ms, compute+sync 17.40 ms ở batch 16), sau đó tối ưu từng bước độc lập: `workers2` → `gpu_preproc` → `batch` → `amp_fp16` → `channels_last` (đạt **24,215.7 img/s** infer = **14.51×**, **4,315.5 img/s** train = **5.13×**, `T_cold = 0.348 s`, giữ nguyên 99.8% dự đoán), đồng thời kiểm chứng `workers8_nogain` (giảm hiệu năng) và `compile` (cold start tăng lên 14.89 s).
2. **S2 (Cụm worker & Autoscaler):** Lưu dự đoán cho `n_workers = 8` trước khi chạy matrix; sửa `demo_spawn.py` (`if __name__ == "__main__":`), `executors.py` (loại bỏ `lambda` không pickle được, cài `run_async` bằng `asyncio.Semaphore`), `shard.py` (`zlib.crc32` trên toàn bộ `parcel_id`, đạt 6,000/6,000 kiện và `imbalance = 1.02×`), đo đường cong Amdahl ($s \approx 0.14$) và viết `policy_queue` đạt `p95_wait = 2 s` (chi phí thấp hơn `policy_cpu` **87.9×**).
3. **S3 (Thiết kế 100×):** Thiết kế **LogiX-VN Automated Parcel Vision Sorter** (3 tầng, `peak_rps = 3,000`, `SLO = 200 ms`) dẫn chiếu trực tiếp các số đo từ S1/S2, kèm 4 manifest Kubernetes và KEDA/Kueue.

Tất cả 5 checkpoint (CP1–CP5) đã hoàn thành; tự kiểm đạt **14/14** tiến độ, **22/22** kiểm tra nhất quán S3 và **67/67** điểm script công khai.

## 3. Kết quả và bằng chứng

### S1 — GPU
- **Tài liệu phân tích:** [`submission/s1/STACK.md`](../../submission/s1/STACK.md), [`submission/s1/OPTIMISE.md`](../../submission/s1/OPTIMISE.md)
- **Kết quả xuất:** [`results/s1.json`](../../results/s1.json) (từ tag `channels_last`)
- **Raw benchmarks & profile:**
  - [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json)
  - [`results/s1/bench_baseline.json`](../../results/s1/bench_baseline.json)
  - Các lượt tối ưu: [`bench_workers2.json`](../../results/s1/bench_workers2.json), [`bench_gpu_preproc.json`](../../results/s1/bench_gpu_preproc.json), [`bench_batch.json`](../../results/s1/bench_batch.json), [`bench_amp_fp16.json`](../../results/s1/bench_amp_fp16.json), [`bench_channels_last.json`](../../results/s1/bench_channels_last.json), [`bench_workers8_nogain.json`](../../results/s1/bench_workers8_nogain.json), [`bench_compile.json`](../../results/s1/bench_compile.json).

### S2 — Cụm worker
- **Dự đoán ban đầu (lưu trước matrix):** [`submission/s2/predictions.yaml`](../../submission/s2/predictions.yaml)
- **Phân tích:** [`submission/s2/FINDINGS.md`](../../submission/s2/FINDINGS.md)
- **Kết quả đo:** [`results/s2.json`](../../results/s2.json), cùng các file chi tiết [`matrix.json`](../../results/s2/matrix.json), [`scale_w1_processes.json`](../../results/s2/scale_w1_processes.json), [`shard.json`](../../results/s2/shard.json), [`autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json).

### S3 — Thiết kế scale
- **File thông số & thiết kế (đủ 8 câu hỏi):** [`submission/s3/design.yaml`](../../submission/s3/design.yaml), [`submission/s3/DESIGN.md`](../../submission/s3/DESIGN.md)
- **Kubernetes Manifests:**
  - [`01-gpu-classifier.yaml`](../../submission/s3/manifests/01-gpu-classifier.yaml)
  - [`02-preprocess-workers.yaml`](../../submission/s3/manifests/02-preprocess-workers.yaml)
  - [`03-autoscaling-keda.yaml`](../../submission/s3/manifests/03-autoscaling-keda.yaml)
  - [`04-kueue-quota.yaml`](../../submission/s3/manifests/04-kueue-quota.yaml)

### Bonus
- **Gloo CPU all-reduce:** [`submission/s2/gloo_allreduce.py`](../../submission/s2/gloo_allreduce.py) và [`results/s2/gloo_allreduce.json`](../../results/s2/gloo_allreduce.json) (so sánh $N=2, 4$ với công thức ring `2(N-1)/N * S / B`).

## 4. Quyết định kỹ thuật & Con số bảo vệ vấn đáp

- **Quyết định chọn `channels_last` thay vì `torch.compile` để export S1:** `torch.compile` không tăng throughput ở trạng thái ổn định (`24,208.6` vs `24,215.7 img/s`) nhưng làm `T_cold_s` tăng từ `0.348 s` lên `14.892 s` (42.8×). Trong autoscaling ở S3, `T_cold` lớn buộc phải giữ dư headroom rất tốn kém.
- **Con số bảo vệ vấn đáp — `X_gpu_img_s = 24,215.66 img/s` (`p95 = 7.94 ms`, `INFER_BATCH = 256`):**
  - *Nguồn & đơn vị:* Đo trên Kaggle Tesla T4 bằng `lab/s1/bench.py` (`bench_channels_last.json`), đơn vị là ảnh/giây (`img/s`).
  - *Tác động khi đầu vào đổi:* Nếu giảm `INFER_BATCH` từ 256 xuống 32–64 để giảm độ trễ chờ gom batch (đáp ứng SLO 200 ms ở S3), thông lượng GPU giảm xuống ~6,000 img/s (1,500 req/s với 4 ảnh/kiện), khiến số GPU T4 cần ở peak `3,000 req/s` tăng từ 1 lên **3 GPU** (`ceil(3000 / (1500 * 0.7))`).

## 5. Khó khăn và cách xử lý

- **Lỗi `spawn` trên Windows (`demo_spawn.py` và `executors.py`):** Dưới `spawn`, process con import lại module và lỗi pickling `lambda`. Đã bọc entry point bằng `if __name__ == "__main__":` và thay `lambda` bằng hàm top-level `_call_star`.
- **Lệch tải và mất dữ liệu khi shard (`shard.py`):** `hash(key)` khác nhau giữa các process và `split("-")[0]` dồn hết kiện hàng vào kho lớn nhất. Đã đổi sang `zlib.crc32(parcel_id.encode("utf-8")) % n`.
- **Chính sách CPU HPA thất bại ở workload IO-bound (`policy.py`):** `CPU_PER_BUSY = 0.15` khiến `policy_cpu` không bao giờ scale up (`p95_wait = 227 s`). Đã viết `policy_queue` dựa trên độ dài hàng đợi, tốc độ xử lý mỗi chu kỳ và cửa sổ cooldown theo `cold_s`.

## 6. Tự đánh giá

- `python run.py status`: **14/14** mục hoàn tất.
- `python run.py s3 check`: **22/22** kiểm tra nhất quán đạt.
- `python run.py grade`: **67/67** điểm script công khai ước tính (lưu ý đây là điểm tự kiểm công khai trên public seeds; điểm chính thức phụ thuộc thêm vào seed ẩn và 33 điểm TA chấm nội dung + vấn đáp).
- **Công cụ AI đã dùng:** Sử dụng trợ lý AI trong IDE để hỗ trợ rà soát lỗi `spawn`/pickling, thiết kế cấu trúc kernel chạy trên Kaggle và kiểm tra tính nhất quán YAML; toàn bộ số đo S1/S2/Bonus được chạy trực tiếp trên GPU Kaggle T4 và laptop cá nhân, tự kiểm chứng lại qua `run.py grade`.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn và rubric chính thức trong repo đề bài `VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform` (`docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `docs/yolox-challenge.md`).
- YOLOX 0.3.0 (Apache-2.0): `https://github.com/Megvii-BaseDetection/YOLOX` và weights `yolox_tiny.pth` (`0.1.1rc0`).

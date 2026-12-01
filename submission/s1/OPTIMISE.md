# Tối ưu hóa GPU · S1 (`lab/s1/pipeline.py` trên Tesla T4)

Môi trường đo: **NVIDIA Tesla T4 (15,360 MiB, `sm_75`)**, 4 vCPU, Python `3.13.16`, PyTorch `2.11.0+cu130`, cuDNN `92700` ([`results/env.json`](../../results/env.json)).

## 1. Đo Baseline và Profile trước khi sửa

- **Profile baseline** ([`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json)):
  - `data_wait_ms = 6.74 ms` / step (batch 16)
  - `compute_ms = 17.40 ms` / step (bao gồm H2D copy, kernel launch overhead, FP32 compute và `loss.item()` sync mỗi step)
- **Benchmark baseline** ([`results/s1/bench_baseline.json`](../../results/s1/bench_baseline.json)):
  - Train: **840.6 img/s** (`11.90 s/epoch`, `loss_tail_mean = 1.8335`)
  - Infer: **1,668.8 img/s** (`p50 = 4.09 ms`, `p95 = 4.30 ms`, `cold_start_s = 0.187 s`, `agreement = 1.0000`)

## 2. Bảng tổng hợp các lượt đo

| Tag | Thay đổi chính | Train (img/s) | Train speedup | Loss tail | Infer (img/s) | Infer speedup | p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | FP32, batch=16, workers=0, PIL CPU | 840.6 | 1.00× | 1.8335 | 1,668.8 | 1.00× | 4.30 | 0.187 | 1.0000 |
| `workers2` | `NUM_WORKERS=2`, `pin_memory=True`, `persistent_workers` | 1,019.8 | 1.21× | 1.8697 | 2,442.5 | 1.46× | 6.94 | 0.247 | 1.0000 |
| `gpu_preproc` | Gửi `uint8` 32×32, resize + normalize trên GPU | 935.4 | 1.11× | 1.8910 | 2,686.8 | 1.61× | 5.94 | 0.230 | 0.9935 |
| `batch` | `BATCH_SIZE=128`, `INFER_BATCH=256`, bỏ sync `.item()` | 2,363.5 | 2.81× | 1.7547 | 7,268.6 | 4.36× | 32.98 | 0.287 | 0.9975 |
| `amp_fp16` | Train `autocast(fp16)+GradScaler`, Infer `model.half()` | 3,517.4 | 4.18× | 1.7772 | 18,704.7 | 11.21× | 11.28 | 0.353 | 0.9970 |
| **`channels_last`** | **Layout `torch.channels_last` (NHWC) cho model & input** | **4,315.5** | **5.13×** | **1.7554** | **24,215.7** | **14.51×** | **7.94** | **0.348** | **0.9980** |
| `workers8_nogain` | *(Thử nghiệm không hiệu quả)* Tăng `NUM_WORKERS=8` | 4,145.4 | 4.93× | 1.7554 | 20,210.8 | 12.11× | 7.89 | 0.466 | 0.9980 |
| `compile` | Thêm `torch.compile(model)` trong `prepare_for_inference` | 4,289.9 | 5.10× | 1.7554 | 24,208.6 | 14.51× | 7.45 | 14.892 | 0.9985 |

## 3. Phân tích từng lượt (Nút thắt → Thay đổi → Số trước/sau → Vì sao)

### Tag 1: `workers2`
- **Nút thắt thấy:** Profile cho thấy `data_wait_ms = 6.74 ms` (~28% thời gian step) vì `NUM_WORKERS=0` buộc main thread vừa decode/resize PIL trên CPU vừa điều phối GPU, và `pin_memory=False` làm H2D copy phải qua vùng nhớ pageable.
- **Đổi gì:** Bật `NUM_WORKERS=2`, `pin_memory=True`, `persistent_workers=True`, và `non_blocking=True` khi chuyển tensor sang GPU.
- **Trước → Sau:** Train `840.6 → 1,019.8 img/s` (`1.21×`), Infer `1,668.8 → 2,442.5 img/s` (`1.46×`).
- **Vì sao:** 2 worker process chạy song song việc chuẩn bị batch tiếp theo trên CPU trong lúc GPU đang tính batch hiện tại, còn pinned memory giúp DMA transfer nhanh hơn.

### Tag 2: `gpu_preproc`
- **Nút thắt thấy:** Tiền xử lý ảnh (resize 32×32 → 64×64 bằng PIL + chuyển `float32`) trên 4 vCPU vẫn tốn CPU và làm payload qua PCIe lớn gấp 4 lần (`float32` 64×64×3 = 48 KB/ảnh so với `uint8` 32×32×3 = 3 KB/ảnh, thực tế giảm **16×** băng thông H2D).
- **Đổi gì:** `ParcelImages` trả thẳng tensor `uint8` 32×32 từ RAM; chuyển `F.interpolate(..., size=(64,64), mode="bilinear")` và chuẩn hóa `(x/255 - mean)/std` lên GPU.
- **Trước → Sau:** Infer `2,442.5 → 2,686.8 img/s` (`1.61×` vs baseline, `agreement = 0.9935`); Train `1,019.8 → 935.4 img/s`.
- **Vì sao:** Giảm mạnh dữ liệu qua PCIe và giải phóng CPU, nhưng vì `BATCH_SIZE` vẫn đang là 16 nên chi phí launch thêm các kernel `interpolate`/`sub_`/`div_` trên batch nhỏ làm train hơi chậm lại cho tới khi tăng batch ở bước sau.

### Tag 3: `batch`
- **Nút thắt thấy:** Batch size 16 quá nhỏ so với 40 SMs của Tesla T4 (chiếm dưới 1% VRAM 15 GB), khiến GPU bị kernel-launch bound; đồng thời `loss.item()` gọi mỗi step ép CPU-GPU đồng bộ 625 lần/epoch.
- **Đổi gì:** Tăng `BATCH_SIZE=128`, `INFER_BATCH=256`, dùng `opt.zero_grad(set_to_none=True)` và giữ `loss.detach()` trên GPU tới cuối epoch mới gọi `.item()`.
- **Trước → Sau:** Train `935.4 → 2,363.5 img/s` (`2.81×` vs baseline, `loss = 1.7547`), Infer `2,686.8 → 7,268.6 img/s` (`4.36×` vs baseline).
- **Vì sao:** Batch lớn giúp lấp đầy các SM trên GPU và giảm 8–16× số lần launch kernel cũng như loại bỏ đồng bộ CPU-GPU từng bước. Lưu ý `p95` mỗi batch tăng từ `5.94 ms` lên `32.98 ms` — minh họa rõ đánh đổi giữa throughput và latency theo batch size.

### Tag 4: `amp_fp16`
- **Nút thắt thấy:** Toàn bộ tính toán đang chạy ở FP32 (CUDA cores), chưa tận dụng 320 Turing Tensor Cores FP16 của Tesla T4.
- **Đổi gì:** Dùng `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` khi train; chuyển `model.half()` và input `.half()` khi inference.
- **Trước → Sau:** Train `2,363.5 → 3,517.4 img/s` (`4.18×`), Infer `7,268.6 → 18,704.7 img/s` (`11.21×`), `p95` giảm mạnh từ `32.98 ms` xuống `11.28 ms`, `agreement = 0.9970`.
- **Vì sao:** Tensor Cores trên T4 có thông lượng FP16 cao hơn nhiều lần FP32 và giảm một nửa băng thông bộ nhớ cho activation/weights.

### Tag 5: `channels_last` (Cấu hình xuất `results/s1.json`)
- **Nút thắt thấy:** Tensor mặc định ở layout NCHW buộc các kernel Tensor Core của cuDNN (vốn tối ưu cho NHWC) phải tốn chi phí chuyển đổi layout ngầm.
- **Đổi gì:** Chuyển `model` và input tensor sang `memory_format=torch.channels_last`.
- **Trước → Sau:** Train `3,517.4 → 4,315.5 img/s` (**5.13×**), Infer `18,704.7 → 24,215.7 img/s` (**14.51×**), `p50 = 7.29 ms`, `p95 = 7.94 ms`, `cold_start_s = 0.348 s`, `agreement = 0.9980`.
- **Vì sao:** Layout NHWC khớp trực tiếp với Tensor Core kernels trong cuDNN, loại bỏ transpose trung gian và tăng hiệu quả coalesced memory access.

### Tag 6: `workers8_nogain` (Thay đổi KHÔNG giúp ích — giảm hiệu năng)
- **Nút thắt giả định:** Thử tăng `NUM_WORKERS` từ `2` lên `8` với kỳ vọng nạp batch nhanh hơn nữa.
- **Đổi gì:** Chỉ đổi `NUM_WORKERS = 8` (giữ nguyên mọi thứ từ `channels_last`).
- **Trước → Sau:** Train `4,315.5 → 4,145.4 img/s` (**-3.9%**), Infer `24,215.7 → 20,210.8 img/s` (**-16.5%**), `cold_start_s` tăng `0.348 s → 0.466 s`.
- **Vì sao không giúp gì:** VM Kaggle chỉ có **4 vCPU**, và dữ liệu đã nằm sẵn trong RAM dưới dạng `uint8` nên thời gian lấy 1 batch gần như bằng 0. Mở 8 worker process vượt quá số vCPU gây tốn chi phí fork/spawn, tranh chấp IPC queue và context switching.

### Tag 7: `compile` (Đánh đổi Cold Start)
- **Đổi gì:** Bọc `model = torch.compile(model)` trong `prepare_for_inference`.
- **Trước → Sau:** Infer steady-state `24,215.7 → 24,208.6 img/s` (`p95: 7.94 → 7.45 ms`), nhưng **`cold_start_s` nhảy từ `0.348 s` lên `14.892 s` (gấp 42.8×)**.
- **Vì sao:** ResNet-18 ở batch 256 FP16 `channels_last` đã gần bão hòa cuDNN nên `torch.compile` không tăng throughput đáng kể, trong khi chi phí biên dịch TorchInductor/Triton ở batch đầu làm tăng vọt `T_cold` lên ~15 s — rất bất lợi cho autoscaling ở S2/S3. Vì vậy ta xuất `results/s1.json` từ tag `channels_last`.

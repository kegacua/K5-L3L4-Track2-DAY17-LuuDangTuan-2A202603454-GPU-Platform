# GPU Stack · S1 (`Tesla T4` on Kaggle)

Dữ liệu môi trường đo thực tế từ [`results/env.json`](../../results/env.json):

```text
+-----------------------------------------------------------------------+
| Framework Layer : PyTorch 2.11.0+cu130 · torchvision · torch.amp      |
|                   (Python 3.13.16 · x86_64 · Linux 6.18.55+ · 4 vCPU) |
+-----------------------------------------------------------------------+
| CUDA Libraries  : CUDA Runtime 13.0 · cuDNN 92700 (9.2.7)             |
|                   cuBLAS / cuFFT / Tensor Core kernels (NHWC / FP16)  |
+-----------------------------------------------------------------------+
| User-mode Driver: libcuda.so (NVIDIA Driver 580.178.04)               |
+-----------------------------------------------------------------------+
| Kernel Driver   : nvidia.ko (Linux kernel 6.18.55+)                   |
+-----------------------------------------------------------------------+
| Hardware        : NVIDIA Tesla T4 · 15,360 MiB GDDR6                  |
|                   Turing architecture · Compute Capability sm_75 (7.5)|
|                   40 SMs · 320 Turing Tensor Cores (FP16 / INT8)      |
+-----------------------------------------------------------------------+
```

## Câu hỏi kiểm tra hiểu biết tầng

### 1. Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi gặp phải:** Khi gọi `torch.cuda.is_available()` sẽ trả về `False` (kèm cảnh báo) hoặc khi khởi tạo CUDA context sẽ ném ngoại lệ `RuntimeError: The NVIDIA driver on your system is too old (found version ...) ...` / mã lỗi `cudaErrorInsufficientDriver` (error 35).
- **Tầng xảy ra lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (`libcudart` trong wheel PyTorch) và User-mode Driver (`libcuda.so`)**. Driver chỉ hỗ trợ ngược (backward-compatible) với các CUDA Runtime cũ hơn hoặc bằng mức mà phiên bản driver đó cam kết; khi wheel PyTorch yêu cầu CUDA Driver API mới hơn mức `libcuda.so` hiện có cung cấp, `libcuda.so` từ chối khởi tạo context.

### 2. Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

- GPU thực nghiệm của bài này là **NVIDIA Tesla T4** với kiến trúc Turing (**`sm_75`**).
- Một image/binary được biên dịch **chỉ** cho `sm_90` (kiến trúc Hopper, ví dụ H100) mà không kèm mã SASS cho `sm_75` hay PTX fallback (`compute_75` trở xuống) sẽ **không chạy được kernel** trên T4 và báo lỗi runtime:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).
- **Lý do:** Tập lệnh máy (SASS) của Hopper (`sm_90`) không tương thích nhị phân với Turing (`sm_75`), và vì không có PTX trung gian tương thích để driver JIT-compile xuống `sm_75`, CUDA runtime không tìm thấy kernel image hợp lệ để thực thi.

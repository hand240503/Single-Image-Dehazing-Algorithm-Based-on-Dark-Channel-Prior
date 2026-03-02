# Phát triển thuật toán khử sương mù từ ảnh đơn nhất (DCP)

Dự án triển khai thuật toán **Dark Channel Prior (DCP)** cho bài toán khử sương mù từ một ảnh đầu vào, dựa trên **Atmospheric Scattering Model**:

\[
I(x) = J(x)\,t(x) + A(1 - t(x))
\]

Trong đó:
- `I(x)`: ảnh quan sát có sương mù  
- `J(x)`: ảnh khôi phục mong muốn  
- `t(x)`: bản đồ truyền dẫn  
- `A`: ánh sáng môi trường (atmospheric light)

Pipeline xử lý:
1. Tính dark channel  
2. Ước lượng `A`  
3. Ước lượng thô `t(x)` theo DCP  
4. Làm mịn `t(x)` bằng **Guided Filter** để giảm hiệu ứng viền halo  
5. Khôi phục ảnh `J(x)`  
6. Đánh giá bằng **PSNR** và **SSIM**

## 1) Cài đặt môi trường

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Cấu trúc dữ liệu đề nghị

```text
SOTS/
  indoor/
    hazy/
    gt/
  outdoor/
    hazy/
    gt/
  datasets/
    RESIDE/
      ...
    Haze4K/
      ...
```

> Lưu ý: script tự ghép cặp `hazy/gt` theo tên file (hoặc phần trước dấu `_` với một số tên file RESIDE).

Kiểm tra nhanh cấu trúc dữ liệu và số lượng ảnh:

```bash
python scripts/check_dataset.py --root .
```

## 3) Cách chạy các file

### 3.0 Chạy GUI (chọn 1 ảnh và xem kết quả trực tiếp)

```bash
python scripts/gui_dcp.py
```

Trong GUI:
- Bấm **Chọn ảnh Hazy** để nạp ảnh đầu vào  
- Bấm **Chạy DCP** để xử lý  
- Bấm **Lưu ảnh kết quả** để lưu ảnh sau khử sương mù  
- Có thể chỉnh nhanh tham số `patch_size`, `omega`, `t0`, `guide_radius`, `guide_eps`

### 3.1 Chạy khử sương mù cho một thư mục ảnh

```bash
python scripts/run_dehaze.py --input indoor/hazy --output results/indoor_dehazed --save-transmission --patch-size 15 --omega 0.95 --t0 0.1 --guide-radius 40 --guide-eps 0.001
```

### 3.2 Đánh giá PSNR/SSIM

```bash
python scripts/evaluate.py --hazy-dir indoor/hazy --gt-dir indoor/gt --out-csv results/indoor_eval.csv --save-images-dir results/indoor_eval_images
```

Kết quả:
- Mỗi ảnh có `psnr`, `ssim`
- Dòng cuối cùng `MEAN` là giá trị trung bình toàn bộ tập

### 3.3 So sánh nhiều cấu hình tham số (Grid Search)

```bash
python scripts/grid_search.py --hazy-dir indoor/hazy --gt-dir indoor/gt --out-csv results/indoor_grid_search.csv --patch-sizes 15,31 --omegas 0.9,0.95,0.98 --t0s 0.08,0.1,0.15 --guide-radii 20,40,60 --guide-epsilons 0.0005,0.001,0.005
```

File CSV sẽ được sắp xếp theo `mean_ssim` và `mean_psnr` giảm dần; dòng đầu là cấu hình tốt nhất.

## 4) Mô tả mã nguồn

- `src/dcp.py`: triển khai đầy đủ DCP + Guided Filter  
- `src/metrics.py`: tính PSNR/SSIM  
- `src/dataset_utils.py`: đọc ảnh, ghép cặp hazy/gt  
- `scripts/run_dehaze.py`: khử sương mù hàng loạt  
- `scripts/evaluate.py`: đánh giá một cấu hình  
- `scripts/grid_search.py`: đánh giá nhiều cấu hình  
- `scripts/check_dataset.py`: kiểm tra cấu trúc và số lượng ảnh  
- `scripts/gui_dcp.py`: giao diện GUI để xử lý ảnh đơn

## 5) Gợi ý phân tích sai số và cải tiến

Khi đánh giá trên ảnh thực tế (ngoài tập chuẩn), nên phân tích:
- Vùng trời sáng hoặc nguồn sáng mạnh gây sai lệch ước lượng `A`
- Vùng vật thể màu trắng dễ bị tăng cường quá mức
- Mất chi tiết ở vùng xa (độ sâu lớn)

Hướng cải tiến tiếp theo:
- Thay Guided Filter bằng Soft Matting (chất lượng cao hơn nhưng chậm hơn)
- Ước lượng atmospheric light có phân vùng (segmentation-aware)
- Kết hợp cân bằng màu (color constancy) để giảm ám màu sau khử sương mù

## 6) Bộ dữ liệu thực nghiệm

Do kích thước lớn, bộ dữ liệu **không được đính kèm trong repo**. Bạn đặt dữ liệu vào các thư mục ở mục (2), sau đó chạy các script ở mục (3).

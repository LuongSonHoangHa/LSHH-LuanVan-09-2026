# Hướng dẫn chạy trên Google Colab + Google Drive (Multi-Account Resume)

Hệ thống được thiết kế để huấn luyện và đánh giá 6 mô hình đối sánh sản phẩm trên Google Colab GPU (NVIDIA Tesla T4 16 GB), lưu trữ bền vững trên Google Drive và có thể tiếp tục từ bất kỳ tài khoản Google khác nếu hết hạn mức GPU.

## 1. Cấu trúc thư mục trên Google Drive (`MyDrive/LuanVan_Colab`)

Tạo thư mục `LuanVan_Colab` trong `My Drive` với cấu trúc:

```text
MyDrive/LuanVan_Colab/
├── code/
│   └── shopee_match/           # Copy nguyên thư mục shopee_match/ từ repo này (hoặc nén shopee_match.zip)
├── data/                       # Upload từ data/processed/ (hoặc để 00_Prepare_Data.ipynb tự tạo từ raw/)
│   ├── READY.json
│   ├── images.zip
│   └── splits/
│       ├── train.csv
│       ├── val.csv
│       ├── test_en.csv
│       ├── test_vi.csv
│       ├── label_map.json
│       └── split_summary.json
├── raw/                        # Chỉ cần nếu không upload sẵn data/ (gồm english.csv, vietnamese.csv, english/, vietnamese/)
├── pretrained/                 # Cache trọng số nền tảng dùng chung giữa mọi mô hình & tài khoản (torch/, huggingface/, timm/)
└── results/
    └── exp_seed2000/
        ├── E5-Large/           # Mô hình 1 (M1)
        ├── NFNet-F0/           # Mô hình 2 (M2)
        ├── LateFusion/         # Mô hình 3 (M3)
        ├── EarlyConcat/        # Mô hình 4 (M4)
        ├── CLIP-Frozen/        # Mô hình 5 (M5)
        ├── CLIP/               # Mô hình 6 (M6)
        └── evaluation/         # Bảng 4.3–4.8 (.csv) & test_comparison.png (tạo bởi Notebook 07)
```

> Lưu ý: Bộ dữ liệu `data/processed/` đã được tạo sẵn trên máy cục bộ bằng `python -m shopee_match.run prepare` (Seed 2000, tỷ lệ 70/10/20 theo từng ngôn ngữ, Zero Group Leakage). Bạn chỉ cần upload `data/processed/*` lên `MyDrive/LuanVan_Colab/data/` và thư mục `shopee_match/` lên `MyDrive/LuanVan_Colab/code/shopee_match/`.

## 2. Thứ tự chạy các Notebook (`notebooks/`)

1. `00_Prepare_Data.ipynb`: Kiểm tra `READY.json`, `images.zip` và thống kê `split_summary.json` (hoặc tạo mới từ `raw/`).
2. Chạy độc lập (có thể chạy song song trên hai tài khoản/tab Colab khác nhau):
   - `01_Train_E5.ipynb` (**M1**: `multilingual-E5-large + ArcFace`)
   - `02_Train_NFNet_F0.ipynb` (**M2**: `NFNet-F0 + GeM + ArcFace`)
   - `05_CLIP_Frozen.ipynb` (**M5**: `OpenCLIP xlm-roberta-base-ViT-B-32` Frozen + kNN)
   - `06_Train_CLIP_Finetune.ipynb` (**M6**: `OpenCLIP xlm-roberta-base-ViT-B-32` Fine-tuned + ArcFace)
3. Sau khi **cả M1 và M2 hoàn tất** (`run/result.json` đã tồn tại):
   - `03_Late_Fusion.ipynb` (**M3**: ghép nối có trọng số M1 + M2, chọn $\alpha^*$ và $\tau^*$ trên `val`)
   - `04_Train_Early_Concat.ipynb` (**M4**: huấn luyện `EarlyConcatFusionMLP` + ArcFace trên vector trích xuất từ `best.pt` của M1 và M2)
4. Sau khi **tất cả 6 mô hình đã có `run/result.json`**:
   - `07_Evaluate_All.ipynb`: Khóa ngưỡng $\tau^*$ trên `val`, đánh giá **một lần** trên `test_en` và `test_vi` tách riêng (Raw & DBA + $\alpha$-QE), xuất `table_4_3` đến `table_4_8` và `test_comparison.png`.

## 3. Cơ chế Checkpoint 10 phút & Chuyển tài khoản Google

- Trong quá trình huấn luyện, hệ thống tự động lưu `last.pt` sau mỗi **10 phút** (`SAVE_SECONDS = 600`) và cuối mỗi epoch, đồng thời cập nhật `progress.json` mỗi 60 giây. Nếu bị ngắt giữa epoch, lần chạy tiếp theo sẽ phục hồi đúng vị trí batch còn lại với đúng seed 2000.
- Để chạy tiếp trên một tài khoản Google khác:
  1. Từ tài khoản chính, chia sẻ thư mục `LuanVan_Colab` cho tài khoản phụ với quyền **Editor**.
  2. Trên Google Drive của tài khoản phụ, vào *Shared with me* -> chuột phải `LuanVan_Colab` -> **Organize** -> **Add shortcut** -> **My Drive** (hoặc đặt đường dẫn tường minh vào `PROJECT_OVERRIDE` ở Cell 1).
  3. Mở đúng notebook đang chạy dở và chạy tuần tự từ Cell 1 trở xuống. Hệ thống kiểm tra fingerprint dựa trên `{model, hyperparams, splits/*.csv, label_map.json}` (không khóa theo đường dẫn Drive hay tên tài khoản).
- **Xử lý khóa `ACTIVE_RUN` khi phiên trước bị sập đột ngột:**
  Mỗi mô hình có một khóa thư mục `ACTIVE_RUN` tránh hai tab Colab ghi đè nhau. Nếu phiên trước bị ngắt bất ngờ để lại `ACTIVE_RUN` cũ, hãy chắc chắn không còn tab nào đang chạy mô hình đó rồi đổi `CLEAR_STALE_LOCK = True` ở Cell 4 và chạy lại Cell 4–6.


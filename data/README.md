# Thư mục `data/`

Quản lý dữ liệu thô (`raw/`) và dữ liệu đã tiền xử lý (`processed/`) cho **2 bộ dữ liệu rủi ro tín dụng độc lập** của dự án.

> **Không commit dữ liệu:** toàn bộ nội dung trong `data/raw/` và `data/processed/` đều nằm trong `.gitignore`.

## 1. Hai bộ dữ liệu sử dụng

| Bộ dữ liệu | Nguồn (Kaggle) | Quy mô (có nhãn) | Nhãn dương (`= 1`) | Tỷ lệ dương |
|---|---|---|---|---|
| `give_me_some_credit` | [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) | 150.000 dòng, 10 đặc trưng gốc | `SeriousDlqin2yrs`: quá hạn ≥ 90 ngày trong 2 năm | ~6,68% |
| `home_credit_default_risk` | [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) | 307.511 dòng + 6 bảng lịch sử tín dụng | `TARGET`: gặp khó khăn trả nợ | ~8,07% |

## 2. Cấu trúc thư mục

```text
data/
├── raw/
│   ├── give_me_some_credit/        # cs-training.csv, cs-test.csv, ...
│   └── home_credit_default_risk/   # application_train.csv, application_test.csv, bureau*, previous_application*, ...
└── processed/
    ├── give_me_some_credit/        # sinh từ notebooks/02a_GiveMeSomeCredit_Preprocessing.ipynb
    │   ├── train/                  # raw.csv, numeric.csv, woe.csv, sample_weight.csv
    │   ├── validation/             # raw.csv, numeric.csv, woe.csv
    │   ├── test/                   # raw.csv, numeric.csv, woe.csv
    │   ├── competition/            # tập Kaggle không nhãn
    │   └── iv.csv, woe_bins.csv, numeric_fit.csv, summary.json
    └── home_credit_default_risk/   # sinh từ notebooks/02b_HomeCredit_Preprocessing.ipynb
        ├── train/                  # features.csv.gz, numeric.csv.gz, woe.csv.gz, sample_weight.csv
        ├── validation/             # features.csv.gz, numeric.csv.gz, woe.csv.gz
        ├── test/                   # features.csv.gz, numeric.csv.gz, woe.csv.gz
        ├── competition/            # tập Kaggle không nhãn
        └── iv.csv, woe_bins.csv, numeric_fit.csv, summary.json
```

**Chia tập (Stratified, `seed = 42`):** `train` 60% / `validation` 20% / `test` 20%.

| Bộ dữ liệu | `train` | `validation` | `test` | `competition` (không nhãn) |
|---|---:|---:|---:|---:|
| `give_me_some_credit` | 89.998 | 30.002 | 30.000 | 101.503 |
| `home_credit_default_risk` | 184.506 | 61.502 | 61.503 | 48.744 |

**Biến thể đặc trưng trong mỗi split:**
- `raw.csv` / `features.csv.gz`: đặc trưng gốc/tổng hợp trước khi fit biến đổi số (phù hợp cho mô hình cây xử lý missing gốc như LightGBM/CatBoost).
- `numeric.csv(.gz)`: đã impute/winsorize/encode theo tham số fit trên `train`.
- `woe.csv(.gz)`: đã mã hóa Weight of Evidence theo bin fit trên `train` (phù hợp cho Logistic Regression / Scorecard).

## 3. Cách tái tạo dữ liệu

1. Tải dữ liệu từ 2 cuộc thi Kaggle ở mục 1 và giải nén vào đúng `data/raw/give_me_some_credit/` và `data/raw/home_credit_default_risk/`.
2. Chạy lần lượt 2 notebook tiền xử lý từ thư mục gốc dự án:
   - [notebooks/02a_GiveMeSomeCredit_Preprocessing.ipynb](../notebooks/02a_GiveMeSomeCredit_Preprocessing.ipynb)
   - [notebooks/02b_HomeCredit_Preprocessing.ipynb](../notebooks/02b_HomeCredit_Preprocessing.ipynb)

## 4. Nguyên tắc bắt buộc

- **Không gộp** hai bộ dữ liệu (khác định nghĩa nhãn, quần thể và đặc trưng).
- **Chống data leakage:** mọi tham số (imputer, winsorization, encoder, scaler, WoE/IV, `sample_weight`) chỉ fit trên `train`.
- **Phân vai tập dữ liệu:** `train` để huấn luyện/resample; `validation` để chọn mô hình, tuning và chọn ngưỡng; `test` giữ nguyên phân bố gốc và **chỉ dùng đánh giá cuối**.

# Mô hình (`models/`)

Lưu trữ các mô hình đã huấn luyện, dự đoán và metadata (registry/scorecard) cho đề tài **Đánh giá rủi ro tín dụng bằng Machine Learning**, chạy độc lập trên 2 bộ dữ liệu (`give_me_some_credit` và `home_credit_default_risk`).

> **Không commit artifact mô hình:** toàn bộ file `.joblib` trong `models/` đều nằm trong `.gitignore`.

## 1. Các nhóm mô hình sử dụng

| Nhóm mô hình | Thuật toán & mục tiêu | Đầu vào khuyến nghị | Trạng thái / Phụ trách |
|---|---|---|---|
| **Baseline** | **Logistic Regression + WoE** để xây dựng Credit Scorecard (dễ diễn giải, tuyến tính) | `woe.csv(.gz)` | Đang triển khai — *Quân* |
| **Gradient Boosting** | **LightGBM** xử lý dữ liệu bảng lớn, quan hệ phi tuyến và giá trị thiếu | `raw.csv` / `features.csv.gz` hoặc `numeric.csv(.gz)` | Đã có pipeline (`03b-light-gbm.ipynb`) |
| **Tabular ML / Foundation Model** | Thử nghiệm **TabPFN**, **FT-Transformer** hoặc **TabNet** | `numeric.csv(.gz)` | *Chưa hoàn thành* |

## 2. Cấu trúc đầu ra

```text
models/
├── <model>/                            # lưu riêng theo họ mô hình (vd: lightgbm/)
│   ├── <dataset>.joblib                # mô hình đã huấn luyện
│   ├── <dataset>_predictions.joblib    # xác suất dự đoán trên các split để đánh giá
│   └── <dataset>_registry.json         # siêu tham số, random_state, metric CV/validation
└── <dataset>_*.joblib / *.json         # artifact tổng hợp từ notebook 03 (registry, selection, scorecard_meta)
```

## 3. Notebook huấn luyện

- [notebooks/03_Modeling.ipynb](../notebooks/03_Modeling.ipynb) — pipeline huấn luyện, CV, tuning và lưu mô hình tổng hợp.
- [notebooks/03b-light-gbm.ipynb](../notebooks/03b-light-gbm.ipynb) — huấn luyện và lưu artifact LightGBM vào `models/lightgbm/`.

## 4. Nguyên tắc huấn luyện bắt buộc

- **Huấn luyện riêng** cho từng bộ dữ liệu (`give_me_some_credit`, `home_credit_default_risk`); cố định `random_state = 42`.
- **Xử lý mất cân bằng** (class weights, `sample_weight`, hoặc resampling) chỉ áp dụng trên `train`.
- **Chọn mô hình, tuning siêu tham số và chọn ngưỡng** chỉ dùng `train` (CV) và `validation` — tuyệt đối không dùng `test`.
- Mọi siêu tham số quan trọng phải được ghi lại trong `*_registry.json` để đảm bảo khả năng tái lập.

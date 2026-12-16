# Đánh giá rủi ro tín dụng bằng Machine Learning

**Nhóm 14 — Bài tập lớn môn Học máy**

Xây dựng và so sánh các mô hình dự đoán rủi ro tín dụng trên **hai bộ dữ liệu độc lập**, tập trung vào chống rò rỉ dữ liệu, xử lý mất cân bằng lớp, tối ưu ngưỡng quyết định theo chi phí FN/FP và phân tích lỗi.


## 1. Bộ dữ liệu

| Bộ dữ liệu | Nguồn | Quy mô (có nhãn) | Nhãn dương (`= 1`) | Tỷ lệ dương |
|---|---|---|---|---|
| [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) | Kaggle | 150.000 hồ sơ, 10 đặc trưng gốc | `SeriousDlqin2yrs`: quá hạn ≥ 90 ngày trong 2 năm | ~6,68% |
| [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) | Kaggle | 307.511 hồ sơ + 6 bảng lịch sử | `TARGET`: gặp khó khăn thanh toán | ~8,07% |

- Hai bộ dữ liệu được xử lý và huấn luyện **độc lập** (không gộp nhãn hay đặc trưng).
- Chia tập Stratified (`random_state = 42`): `train` 60% / `validation` 20% / `test` 20%.

## 2. Cấu trúc dự án

```text
.
├── notebooks/         # Toàn bộ mã nguồn thực nghiệm (chạy theo thứ tự 01 → 06)
├── data/              # Dữ liệu raw/ và processed/ (không commit — xem data/README.md)
├── models/            # Mô hình, dự đoán và registry (xem models/README.md)
├── reports/           # Bảng kết quả, biểu đồ và báo cáo (xem reports/README.md)
├── requirements.txt   # Thư viện Python cần thiết
└── AGENTS.md          # Quy ước kỹ thuật và quy trình cộng tác
```

## 3. Luồng chạy nhanh

1. **Cài đặt môi trường** và tải dữ liệu Kaggle vào `data/raw/give_me_some_credit/` cùng `data/raw/home_credit_default_risk/` (chi tiết tại [data/README.md](data/README.md)):
   ```bash
   pip install -r requirements.txt
   ```
2. **Chạy tuần tự các notebook** từ thư mục gốc:
   - `01_EDA.ipynb` — Khám phá dữ liệu, kiểm tra mất cân bằng, missing và ngoại lai.
   - `02a_GiveMeSomeCredit_Preprocessing.ipynb`, `02b_HomeCredit_Preprocessing.ipynb` *(hoặc `02_Preprocessing_Feature_Engineering.ipynb`)* — Chia tập và tạo đặc trưng (`raw`/`features`, `numeric`, `woe`, `sample_weight`).
   - `03a_Logistic_WoE_Credit_Scorecard.ipynb`, `03b-light-gbm.ipynb` *(và `03_Modeling.ipynb`)* — Huấn luyện Baseline Scorecard (Logistic + WoE), LightGBM và các mô hình so sánh.
   - `04_Evaluation_Error_Analysis.ipynb` — Đánh giá trên `test`, tối ưu ngưỡng theo chi phí FN/FP và phân tích nhóm lỗi.
   - `05_Advanced_XAI_Calibration_Fairness.ipynb` — Giải thích mô hình (SHAP/LIME), hiệu chỉnh xác suất (calibration) và kiểm tra công bằng (fairness).
   - `06_Report.ipynb` — Tổng hợp kết quả vào `reports/report.md`.

## 4. Nguyên tắc cốt lõi

- **Chống rò rỉ dữ liệu:** Mọi tham số biến đổi (imputer, winsorize, encoder, scaler, WoE/IV, `sample_weight`) chỉ được fit trên `train` hoặc fold train.
- **Tách biệt vai trò tập dữ liệu:** Cân bằng lớp chỉ áp dụng trên `train`; chọn mô hình, tuning và chọn ngưỡng trên `train`/`validation`; `test` giữ nguyên phân bố gốc và chỉ dùng đánh giá cuối.
- **Chỉ số đánh giá:** Báo cáo ROC-AUC, Gini, KS, PR-AUC, Recall, Precision, F1, Confusion Matrix và chi phí FN/FP. SHAP/LIME chỉ là công cụ giải thích mô hình, không phải bằng chứng nhân quả hay công bằng.
- **Quản lý Git:** Mọi mã nguồn đặt trong `notebooks/`; không commit dữ liệu, file `.joblib` hoặc biểu đồ sinh ra.

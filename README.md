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
├── notebooks/         # Toàn bộ mã nguồn thực nghiệm (chạy theo thứ tự 01 → 07)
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
   - `05_Advanced_XAI_Calibration_Fairness.ipynb` — Giải thích SHAP, thử nghiệm TabNet, hiệu chỉnh xác suất và kiểm tra công bằng.
   - `06_Report.ipynb` — Tổng hợp kết quả vào `reports/report.md`.
   - `07_Dashboard_Export.ipynb` — Chuẩn bị dữ liệu cục bộ cho dashboard HTML.

## 4. Nguyên tắc cốt lõi

- **Chống rò rỉ dữ liệu:** Mọi tham số biến đổi (imputer, winsorize, encoder, scaler, WoE/IV, `sample_weight`) chỉ được fit trên `train` hoặc fold train.
- **Tách biệt vai trò tập dữ liệu:** Cân bằng lớp chỉ áp dụng trên `train`; chọn mô hình, tuning và chọn ngưỡng trên `train`/`validation`; `test` giữ nguyên phân bố gốc và chỉ dùng đánh giá cuối.
- **Chỉ số đánh giá:** Báo cáo ROC-AUC, Gini, KS, PR-AUC, Recall, Precision, F1, Confusion Matrix và chi phí FN/FP. SHAP/LIME chỉ là công cụ giải thích mô hình, không phải bằng chứng nhân quả hay công bằng.
- **Quản lý Git:** Mã thực nghiệm ML nằm trong `notebooks/`, giao diện nằm trong `dashboard/`; không commit dữ liệu, file `.joblib` hoặc biểu đồ sinh ra.

## Chạy thực nghiệm nâng cao

1. Tạo môi trường Python và cài `pip install -r requirements.txt`.
2. Chạy `notebooks/02a_GiveMeSomeCredit_Preprocessing.ipynb` và `notebooks/02b_HomeCredit_Preprocessing.ipynb` để tạo train, validation và test trong `data/processed/`.
3. Chạy `notebooks/05_Advanced_XAI_Calibration_Fairness.ipynb` từ thư mục gốc hoặc `notebooks/`.

Notebook 05 tự huấn luyện LightGBM và TabNet cho từng bộ. TabNet mặc định dùng tối đa 20.000 dòng train và 64 đặc trưng để giới hạn tài nguyên. Tham số và ngưỡng được lưu cùng mô hình.

Validation được chia thành các phần độc lập để dừng sớm TabNet, fit Platt và chọn ngưỡng theo chi phí giả định FN = 5 × FP. Test chỉ dùng đánh giá cuối. Xem `reports/advanced/metrics.csv` để so sánh ROC-AUC, PR-AUC, Brier, log loss, Gini, KS, precision, recall, F1 và ma trận nhầm lẫn. Báo cáo tiếng Việt ở `reports/advanced/bao_cao.md`, biểu đồ trong `reports/advanced/figures/`; mô hình trong `models/advanced/`.

SHAP giải thích log-odds của LightGBM gốc; đóng góp này không phân rã trực tiếp xác suất sau Platt. CSV giải thích từng hồ sơ test gồm ba yếu tố quan trọng nhất và kết quả phê duyệt giả lập. Kiểm toán công bằng mô tả tỷ lệ phê duyệt, TPR, FPR, precision và Brier theo nhóm dữ liệu hiện có; chênh lệch không chứng minh quan hệ nhân quả hoặc tuân thủ pháp lý. Giới tính, tuổi và điểm xếp hạng vùng chỉ có thể phân tích khi trường tương ứng tồn tại.

## Phương án Home Credit chỉ dùng hồ sơ chính

Nếu chưa có đủ bảng lịch sử, chạy `notebooks/02c_HomeCredit_Application_Only.ipynb` với hai tệp `application_train.csv` và `application_test.csv`. Notebook lưu vào `data/processed/home_credit_application_only/`, không ghi đè dữ liệu 02b. Notebook 05 tự chọn phương án này nếu chưa có đầu ra 02b; kết quả gắn nhãn `home_credit_application_only`. Phương án này không sử dụng các đặc trưng lịch sử tín dụng và không tương đương pipeline 02b. Ánh xạ mã one-hot về giá trị gốc ở `data/processed/home_credit_application_only/categories.json`. Khi có đủ bảng và chạy 02b, notebook 05 ưu tiên dữ liệu đầy đủ.

Dữ liệu, mô hình, biểu đồ và bảng kết quả sinh ra chỉ lưu cục bộ; không commit các tệp này. Xem `AGENTS.md` để biết quy ước chống rò rỉ và cộng tác.

## Dashboard HTML

Mở [dashboard/index.html](dashboard/index.html) bằng trình duyệt để so sánh mô hình, xem reliability curve, lọc bảng fairness và tra cứu giải thích SHAP theo mã hồ sơ test. Có thể chọn ngẫu nhiên một hồ sơ và tải kết quả dưới dạng CSV. Dashboard chạy cục bộ, không cần máy chủ hoặc kết nối Internet; chức năng tra cứu sử dụng dự đoán đã tính trên tập test và không dự đoán hồ sơ mới.

Sau khi chạy lại notebook 05, chạy [notebook 07](notebooks/07_Dashboard_Export.ipynb) để cập nhật `dashboard/data/`, rồi tải lại trang. Những tệp dữ liệu này được sinh từ kết quả cục bộ và không đưa lên Git; khi sao chép dashboard sang máy khác cần tạo lại chúng hoặc sao chép riêng cả thư mục `dashboard/data/`.

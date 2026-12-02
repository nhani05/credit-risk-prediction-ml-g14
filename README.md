# Đánh giá rủi ro tín dụng bằng Machine Learning

**Nhóm 14 — Bài tập lớn môn Học máy**

Dự án xây dựng và so sánh mô hình phân loại rủi ro tín dụng trên **hai bộ dữ liệu độc lập**, với trọng tâm là chống rò rỉ dữ liệu, xử lý mất cân bằng, chọn ngưỡng theo chi phí FN/FP và phân tích lỗi.

> Đây là dự án học thuật. Không dùng kết quả hoặc mô hình để ra quyết định tín dụng thực tế.

## Bộ dữ liệu

| Bộ | Nguồn | Quy mô | Nhãn |
|---|---|---|---|
| German Credit | [UCI Statlog](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) | 1.000 hồ sơ, 20 đặc trưng | `target = 1`: vỡ nợ |
| Give Me Some Credit | [Kaggle](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) | 150.000 hồ sơ, 10 đặc trưng | `SeriousDlqin2yrs = 1`: quá hạn nghiêm trọng trong 2 năm |

Không gộp hai bộ dữ liệu: khác định nghĩa nhãn, quần thể và đặc trưng. Không commit dữ liệu thô hoặc đã xử lý.

## Cấu trúc

```text
.
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing_Feature_Engineering.ipynb
│   ├── 03_Modeling.ipynb
│   ├── 04_Evaluation_Error_Analysis.ipynb
│   ├── 05_Advanced_XAI_Calibration_Fairness.ipynb
│   └── 06_Report.ipynb
├── models/                # mô hình và registry (không commit)
├── requirements.txt
├── AGENTS.md
└── README.md
```


## Thứ tự chạy

Chạy lần lượt từ thư mục gốc dự án:

1. `01_EDA.ipynb` — tải dữ liệu, EDA, mất cân bằng, missing, ngoại lai, đa cộng tuyến.
2. `02_Preprocessing_Feature_Engineering.ipynb` — chia train/test, imputation, winsorization, đặc trưng nghiệp vụ, WoE/IV, class weights/SMOTE.
3. `03_Modeling.ipynb` — baseline, scorecard WoE, cây/ensemble/SVM/MLP/boosting, CV, tuning, lưu mô hình.
4. `04_Evaluation_Error_Analysis.ipynb` — ROC-AUC, Gini, KS, PR-AUC, F1, threshold theo chi phí, phân tích lỗi.
5. `05_Advanced_XAI_Calibration_Fairness.ipynb` — SHAP/LIME, calibration, TabPFN/TabNet (tùy chọn), fairness audit.
6. `06_Report.ipynb` — tổng hợp kết quả vào `reports/report.md` và phác thảo slide.

Có thể chạy toàn bộ bằng:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_EDA.ipynb --inplace
# ...
```

## Đầu ra

- `data/processed/{dataset}_prep.joblib`: ma trận train/test, WoE, test metadata.
- `models/{dataset}_models.joblib`, `_registry.json`, `_selection.json`, `_scorecard_meta.json`.
- `reports/*.csv`: EDA, CV, tuning, evaluation, threshold, error groups, fairness, calibration.
- `reports/figures/*.png`: ROC, PR, confusion matrix, KS, SHAP, reliability, fairness.
- `reports/report.md`: báo cáo tổng hợp do notebook 06 sinh ra.

Các file trên đều nằm trong `.gitignore`.

## Nguyên tắc bắt buộc

- Chia train/test **trước** khi fit imputer, encoder, scaler, chọn đặc trưng, WoE/IV hoặc ngưỡng.
- Chỉ resample trên train; giữ nguyên phân bố test.
- Không dùng test để chọn mô hình, tuning hay chọn ngưỡng.
- Báo cáo metric phù hợp với mất cân bằng: Recall, Precision, F1, ROC-AUC, PR-AUC, Gini, KS, confusion matrix; giải thích chi phí FP/FN.
- SHAP/LIME là công cụ giải thích, không phải bằng chứng nhân quả hay công bằng.

## Notebook tái tạo dữ liệu Kaggle

- [Give Me Some Credit](notebooks/02a_GiveMeSomeCredit_Preprocessing.ipynb) đọc `data/raw/give_me_some_credit/`.
- [Home Credit Default Risk](notebooks/02b_HomeCredit_Preprocessing.ipynb) đọc `data/raw/home_credit_default_risk/` và tổng hợp các bảng lịch sử.

Mỗi notebook ghi bản numeric, WoE và đặc trưng trước khi fit vào thư mục riêng trong `data/processed/`. Các bộ CSV dùng trực tiếp qua ví dụ `load_split` trong notebook tương ứng. Chuỗi notebook 01–06 tiếp tục dùng định dạng artifact Joblib được mô tả ở mục Đầu ra.

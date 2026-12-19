# Báo cáo kết quả (`reports/`)

Lưu trữ bảng kết quả, biểu đồ trực quan hóa và báo cáo tổng hợp của dự án **Đánh giá rủi ro tín dụng bằng Machine Learning**.

## 1. Mục tiêu báo cáo

Dựa trên kết quả đánh giá và trực quan hóa trên tập `test` độc lập:

- **So sánh kết quả giữa các mô hình** (Baseline Logistic Regression + WoE Scorecard, Gradient Boosting – LightGBM, và các kiến trúc Tabular ML / Foundation Model thử nghiệm).
- **Đối chiếu kết quả trên 2 bộ dữ liệu độc lập** (`give_me_some_credit` và `home_credit_default_risk`), nhận xét sự ổn định và khác biệt theo đặc thù dữ liệu.
- **Phân tích nguyên nhân lỗi (Error Analysis):** mổ xẻ các nhóm False Negative (bỏ sót khách hàng vỡ nợ) và False Positive (từ chối nhầm khách hàng tốt), tối ưu ngưỡng quyết định theo chi phí FN/FP.
- **Đề xuất hướng ứng dụng & giới hạn:** nêu rõ điều kiện áp dụng thực tế, rủi ro thiên lệch và phạm vi học thuật *(không dùng trực tiếp để ra quyết định tín dụng thực tế)*.

## 2. Chỉ số đánh giá & trực quan hóa

Do dữ liệu mất cân bằng mạnh (~6,68% và ~8,07% nhãn dương), báo cáo không dùng Accuracy đơn lẻ mà tập trung vào:

- **Xếp hạng & phân tách rủi ro:** ROC-AUC, Gini ($2 \times \text{AUC} - 1$), KS Statistic, PR-AUC.
- **Phân loại theo ngưỡng & chi phí:** Recall, Precision, F1, Confusion Matrix và phân tích đánh đổi chi phí FN/FP.
- **Giải thích & hiệu chỉnh:** biểu đồ ROC, PR, KS, Confusion Matrix, SHAP/LIME *(chỉ mang tính giải thích mô hình, không phải bằng chứng nhân quả hay công bằng)*, reliability curve (calibration) và fairness audit.

## 3. Cấu trúc đầu ra dự kiến

```text
reports/
├── eda/
│   └── figures/      # biểu đồ phân tích khám phá dữ liệu (.png)
├── <model>/          # kết quả theo từng mô hình (scorecard/, lightgbm/, advanced/)
│   ├── figures/      # biểu đồ .png (ROC, PR, KS, confusion matrix, SHAP, calibration, fairness)
│   ├── *.csv         # bảng tổng hợp CV, tuning, evaluation, threshold, scorecard, fairness
│   └── *.md          # báo cáo/nhật ký đánh giá riêng theo từng mô hình
└── report.md         # báo cáo tổng hợp cuối cùng
```

## 4. Notebook sinh báo cáo

- [notebooks/04_Evaluation_Error_Analysis.ipynb](../notebooks/04_Evaluation_Error_Analysis.ipynb) — đánh giá tổng thể, chọn ngưỡng theo chi phí và phân tích lỗi.
- [notebooks/05_Advanced_XAI_Calibration_Fairness.ipynb](../notebooks/05_Advanced_XAI_Calibration_Fairness.ipynb) — giải thích mô hình (SHAP/LIME), calibration và kiểm tra công bằng.
- [notebooks/06_Report.ipynb](../notebooks/06_Report.ipynb) — tổng hợp bảng biểu và sinh `reports/report.md`.

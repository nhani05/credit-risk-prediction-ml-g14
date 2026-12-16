# Đánh giá rủi ro tín dụng bằng Machine Learning

**Nhóm 14 — Bài tập lớn môn Học máy.** Đây là nghiên cứu học thuật, không dùng mô hình để ra quyết định tín dụng thực tế.

## Dữ liệu

Hai bộ được chia và xử lý độc lập, không gộp đặc trưng hoặc nhãn:

| Bộ | Nguồn gốc | Nhãn dương |
|---|---|---|
| Give Me Some Credit | [Kaggle](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) | `SeriousDlqin2yrs`: quá hạn nghiêm trọng trong 2 năm |
| Home Credit Default Risk | [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) | `TARGET`: gặp khó khăn thanh toán |

Đặt `cs-training.csv`, `cs-test.csv` vào `data/raw/give_me_some_credit/`. Đặt `application_train.csv`, `application_test.csv`, `bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `installments_payments.csv`, `POS_CASH_balance.csv` và `credit_card_balance.csv` vào `data/raw/home_credit_default_risk/`. Dữ liệu không được commit. Bản sao dùng trong lần chạy này: [Give Me Some Credit trên GitHub](https://github.com/wang-weishuai/GiveMeSomeCredit) và [Home Credit trên Hugging Face](https://huggingface.co/datasets/Rohanerk/home-credit-default-risk); đây là bản sao do bên thứ ba cung cấp, không phải tải trực tiếp từ Kaggle.

## Chạy thực nghiệm nâng cao

1. Tạo môi trường Python và cài `pip install -r requirements.txt`.
2. Chạy `notebooks/02a_GiveMeSomeCredit_Preprocessing.ipynb` và `notebooks/02b_HomeCredit_Preprocessing.ipynb` để tạo train, validation và test trong `data/processed/`.
3. Chạy `notebooks/05_Advanced_XAI_Calibration_Fairness.ipynb` từ thư mục gốc hoặc `notebooks/`.

Notebook 05 tự huấn luyện LightGBM và TabNet cho từng bộ. Các notebook 01, 03, 04 và 06 ở nhánh này hiện là khung, không phải đầu vào bắt buộc cho notebook 05. TabNet mặc định dùng tối đa 20.000 dòng train và 64 đặc trưng để giới hạn tài nguyên. Tham số và ngưỡng được lưu cùng mô hình.

Validation được chia thành các phần độc lập để dừng sớm TabNet, fit Platt và chọn ngưỡng theo chi phí giả định FN = 5 × FP. Test chỉ dùng đánh giá cuối. Xem `reports/advanced/metrics.csv` để so sánh ROC-AUC, PR-AUC, Brier, log loss, Gini, KS, precision, recall, F1 và ma trận nhầm lẫn. Báo cáo tiếng Việt ở `reports/advanced/bao_cao.md`, biểu đồ trong `reports/figures/advanced/`; mô hình trong `models/advanced/`.

SHAP giải thích log-odds của LightGBM gốc; đóng góp này không phân rã trực tiếp xác suất sau Platt. CSV giải thích từng hồ sơ test gồm ba yếu tố quan trọng nhất và kết quả phê duyệt giả lập. Kiểm toán công bằng mô tả tỷ lệ phê duyệt, TPR, FPR, precision và Brier theo nhóm dữ liệu hiện có; chênh lệch không chứng minh quan hệ nhân quả hoặc tuân thủ pháp lý. Giới tính, tuổi và điểm xếp hạng vùng chỉ có thể phân tích khi trường tương ứng tồn tại.

## Phương án Home Credit chỉ dùng hồ sơ chính

Nếu chưa có đủ bảng lịch sử, chạy `notebooks/02c_HomeCredit_Application_Only.ipynb` với hai tệp `application_train.csv` và `application_test.csv`. Notebook lưu vào `data/processed/home_credit_application_only/`, không ghi đè dữ liệu 02b. Notebook 05 tự chọn phương án này nếu chưa có đầu ra 02b; kết quả gắn nhãn `home_credit_application_only`. Phương án này không sử dụng các đặc trưng lịch sử tín dụng và không tương đương pipeline 02b. Ánh xạ mã one-hot về giá trị gốc ở `data/processed/home_credit_application_only/categories.json`. Khi có đủ bảng và chạy 02b, notebook 05 ưu tiên dữ liệu đầy đủ.

Dữ liệu, mô hình, biểu đồ và bảng kết quả sinh ra chỉ lưu cục bộ; không commit các tệp này. Xem `AGENTS.md` để biết quy ước chống rò rỉ và cộng tác.

## Dashboard HTML

Mở [dashboard/index.html](dashboard/index.html) bằng trình duyệt để so sánh mô hình, xem reliability curve, lọc bảng fairness và tra cứu giải thích SHAP theo mã hồ sơ test. Có thể chọn ngẫu nhiên một hồ sơ và tải kết quả dưới dạng CSV. Dashboard chạy cục bộ, không cần máy chủ hoặc kết nối Internet; chức năng tra cứu sử dụng dự đoán đã tính trên tập test và không dự đoán hồ sơ mới.

Sau khi chạy lại notebook 05, chạy [notebook 07](notebooks/07_Dashboard_Export.ipynb) để cập nhật `dashboard/data/`, rồi tải lại trang. Những tệp dữ liệu này được sinh từ kết quả cục bộ và không đưa lên Git; khi sao chép dashboard sang máy khác cần tạo lại chúng hoặc sao chép riêng cả thư mục `dashboard/data/`.

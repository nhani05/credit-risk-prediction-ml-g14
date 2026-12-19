# ĐỀ CƯƠNG CHI TIẾT & BỐ CỤC BÁO CÁO BÀI TẬP LỚN HỌC MÁY

- **Đề tài:** Đánh giá rủi ro tín dụng bằng Học máy (Credit Risk Prediction using Machine Learning)
- **Nhóm thực hiện:** Nhóm 14 — Môn Học máy
- **Bộ dữ liệu thực nghiệm:** *Give Me Some Credit* & *Home Credit Default Risk* (Kaggle)

---

## QUY ƯỚC HÌNH THỨC & ĐÁNH SỐ TRANG

1. **Các trang đầu trước phần Mở đầu** *(không đánh số Ả Rập; nếu cần đánh số thì dùng chữ số La Mã thường `i, ii, iii...`)*:
   - Trang bìa chính và trang bìa phụ.
   - Bảng phân công công việc của các thành viên trong nhóm.
   - Mục lục tự động.
   - Danh mục các ký hiệu và chữ viết tắt (`PD`, `WoE`, `IV`, `ROC-AUC`, `PR-AUC`, `KS`, `PSI`, `SHAP`, `GBDT`, `FN`, `FP`...).
   - Danh mục bảng biểu & Danh mục hình vẽ.
2. **Từ phần MỞ ĐẦU trở đi:**
   - Bắt đầu đánh số trang `1, 2, 3...` liên tục cho đến hết báo cáo.
   - **Ngắt trang bắt buộc (`Page Break` / `\newpage`):** Kết thúc phần **MỞ ĐẦU** phải ngắt sang trang mới trước khi vào **CHƯƠNG 1**. Tương tự, mỗi chương lớn, phần **KẾT LUẬN**, **DANH MỤC TÀI LIỆU THAM KHẢO** và **PHỤ LỤC** đều bắt đầu ở một trang mới.
3. **Quy ước đánh số hình, bảng và công thức:**
   - Đánh số theo chương, ví dụ: `Hình 2.1`, `Bảng 4.2`, `Công thức (1.3)`.
   - Tên bảng đặt **phía trên** bảng; tên hình đặt **phía dưới** hình; luôn có câu dẫn chiếu và nhận xét cho mọi hình/bảng đưa vào báo cáo.

| Phần / Chương | Dung lượng dự kiến | Nguồn tư liệu tương ứng trong dự án |
|---|:---:|---|
| **MỞ ĐẦU** | 2 – 3 trang | `README.md`, `AGENTS.md` |
| **CHƯƠNG 1: CƠ SỞ LÝ THUYẾT** | 8 – 10 trang | Tài liệu lý thuyết Logistic/WoE, LightGBM, TabNet, Metrics |
| **CHƯƠNG 2: PHÂN TÍCH VÀ TIỀN XỬ LÝ DỮ LIỆU** | 8 – 10 trang | `01_EDA.ipynb`, `02a`, `02b`, `02c`, `data/README.md` |
| **CHƯƠNG 3: PHƯƠNG PHÁP ĐỀ XUẤT VÀ XÂY DỰNG MÔ HÌNH** | 8 – 10 trang | `03a`, `03b`, `05`, `07`, `models/README.md`, `dashboard/` |
| **CHƯƠNG 4: THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ** | 10 – 12 trang | `04`, `05`, `06`, `reports/scorecard/`, `reports/lightgbm/`, `reports/advanced/` |
| **KẾT LUẬN** | 2 – 3 trang | Tổng hợp đối chiếu mục tiêu & giới hạn thực nghiệm |
| **DANH MỤC TÀI LIỆU THAM KHẢO & PHỤ LỤC** | 4 – 6 trang | Từ điển dữ liệu, bảng điểm Scorecard, link repo |

---

## MỞ ĐẦU
*(Bắt đầu đánh số trang 1, 2, 3...; trình bày ngắn gọn, cô đọng trong 2–3 trang, đảm bảo đầy đủ 5 mục dưới đây; **kết thúc phần Mở đầu bắt buộc ngắt sang trang mới**)*

### 1. Lý do chọn đề tài
- **Bối cảnh thực tế:** Hoạt động cấp tín dụng bán lẻ và tín dụng tiêu dùng là nguồn thu cốt lõi của các ngân hàng và tổ chức tài chính, nhưng luôn đi kèm rủi ro khách hàng mất khả năng thanh toán (vỡ nợ). Trong bối cảnh số lượng hồ sơ vay trực tuyến tăng nhanh với quy mô hàng trăm nghìn bản ghi và nhiều chiều thông tin lịch sử, việc thẩm định thủ công hoặc chỉ dựa vào quy tắc cứng bộc lộ hạn chế về tốc độ và độ chính xác.
- **Thách thức kỹ thuật và động lực nghiên cứu:** Dữ liệu tín dụng thực tế có tính mất cân bằng lớp nghiêm trọng (tỷ lệ vỡ nợ thường chỉ chiếm 6%–8%), chứa nhiều giá trị khuyết thiếu, ngoại lai và đòi hỏi đồng thời hai yêu cầu thường đối lập nhau trong Học máy: **năng lực phân tách rủi ro cao** và **khả năng giải thích minh bạch** cho quyết định từ chối/phê duyệt khoản vay. Do đó, việc nghiên cứu và đối sánh từ mô hình bảng điểm truyền thống (Credit Scorecard) đến các thuật toán Học máy hiện đại trên dữ liệu bảng là bài toán có giá trị thực tiễn lẫn học thuật cao.

### 2. Mục đích và nhiệm vụ nghiên cứu
- **Mục đích nghiên cứu:** Xây dựng, đánh giá và so sánh có hệ thống các mô hình Học máy dự đoán rủi ro vỡ nợ tín dụng, kết hợp hiệu chỉnh xác suất, tối ưu ngưỡng quyết định theo chi phí sai lầm và giải thích mô hình.
- **Phát biểu bài toán Học máy:** Bài toán học có giám sát — **phân loại nhị phân trên dữ liệu dạng bảng mất cân bằng** (*Imbalanced Tabular Binary Classification*). Cho tập dữ liệu $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, trong đó $\mathbf{x}_i \in \mathbb{R}^d$ là vector đặc trưng hồ sơ và lịch sử tín dụng của khách hàng thứ $i$, nhãn mục tiêu $y_i \in \{0, 1\}$ ($y_i = 1$: khách hàng vỡ nợ / quá hạn nghiêm trọng; $y_i = 0$: khách hàng trả nợ bình thường). Mục tiêu là học hàm ước lượng xác suất vỡ nợ (*Probability of Default* — PD) $\hat{p}_i = P(y_i = 1 \mid \mathbf{x}_i)$ và xác định quy tắc phân lớp theo ngưỡng tối ưu chi phí $\hat{y}_i = \mathbb{I}(\hat{p}_i \ge \tau^*)$.
- **Các nhiệm vụ cụ thể:**
  1. Khảo sát, phân tích khám phá (EDA) và thiết kế quy trình tiền xử lý chống rò rỉ dữ liệu cho hai bộ dữ liệu tín dụng độc lập.
  2. Xây dựng mô hình cơ sở **Logistic Regression kết hợp Weight of Evidence (WoE) Scorecard** và các mô hình đối sánh gồm **LightGBM** (Gradient Boosting) và **TabNet** (Deep Tabular Learning).
  3. Hiệu chỉnh xác suất dự đoán (Platt Scaling), tối ưu ngưỡng quyết định dựa trên chi phí bất đối xứng giữa lỗi bỏ sót nợ xấu (FN) và từ chối nhầm khách hàng tốt (FP).
  4. Thực hiện phân tích lỗi (Error Analysis), giải thích mô hình bằng **SHAP**, kiểm toán độ lệch theo nhóm nhân khẩu học (Fairness Audit) và xây dựng giao diện Dashboard tra cứu cục bộ.

### 3. Đối tượng và phạm vi nghiên cứu
- **Đối tượng nghiên cứu:** Các kỹ thuật tiền xử lý đặc thù cho dữ liệu tín dụng (Binning, WoE/IV, tổng hợp đặc trưng đa bảng), các mô hình phân loại trên dữ liệu bảng (Logistic Regression Scorecard, LightGBM, TabNet), kỹ thuật hiệu chỉnh xác suất và giải thích mô hình XAI (SHAP).
- **Phạm vi dữ liệu:** Thực nghiệm tiến hành **độc lập** (tuyệt đối không gộp chung nhãn hay đặc trưng) trên hai bộ dữ liệu công khai quy mô lớn từ Kaggle:
  - *Give Me Some Credit*: 150.000 hồ sơ có nhãn, 10 đặc trưng tài chính cá nhân, tỷ lệ vỡ nợ ~6,68%.
  - *Home Credit Default Risk*: 307.511 hồ sơ vay chính kết hợp 6 bảng lịch sử giao dịch/tín dụng liên quan, tỷ lệ vỡ nợ ~8,07%.
- **Giới hạn phạm vi bài toán:** Nghiên cứu phục vụ mục đích học thuật trong khuôn khổ môn Học máy; dữ liệu chỉ bao gồm các hồ sơ đã được cấp tín dụng trong quá khứ (chưa bao gồm bài toán *Reject Inference* cho hồ sơ bị từ chối từ đầu), chưa xét biến động kinh tế vĩ mô theo thời gian và **không sử dụng trực tiếp đầu ra để ra quyết định cấp tín dụng thực tế**.

### 4. Phương pháp nghiên cứu
- **Phương pháp nghiên cứu lý thuyết:** Tổng hợp cơ sở toán học của mô hình chấm điểm tín dụng truyền thống, thuật toán Gradient Boosting trên cây quyết định, mạng chú ý cho dữ liệu bảng và bộ độ đo chuyên biệt cho dữ liệu mất cân bằng (ROC-AUC, Gini, KS, PR-AUC, Brier Score).
- **Phương pháp thực nghiệm khoa học:**
  - Chia dữ liệu theo chiến lược phân tầng (*Stratified Split* với tỷ lệ `60% Train / 20% Validation / 20% Test`, cố định `random_state = 42`) ngay từ đầu.
  - Tuân thủ nghiêm ngặt nguyên tắc **chống rò rỉ dữ liệu (*Anti-Data Leakage*)**: mọi phép học tham số (xử lý khuyết, cắt ngoại lai, mã hóa WoE/IV, chuẩn hóa, trọng số lớp) chỉ được `fit` trên tập `Train` (hoặc fold train trong Cross-Validation).
  - Tập `Validation` dùng để dừng sớm (Early Stopping), chọn siêu tham số, hiệu chỉnh xác suất và tìm ngưỡng cắt tối ưu; tập `Test` giữ nguyên phân bố gốc và chỉ dùng duy nhất một lần để đánh giá cuối cùng.

### 5. Kết cấu của báo cáo
Ngoài phần Mở đầu, Kết luận, Danh mục tài liệu tham khảo và Phụ lục, nội dung chính của báo cáo được tổ chức thành 4 chương:
- **Chương 1 — Cơ sở lý thuyết:** Tổng quan bài toán đánh giá rủi ro tín dụng, cơ sở toán học của các thuật toán Học máy sử dụng (Logistic Regression, LightGBM, TabNet), các kỹ thuật tiền xử lý đặc thù (WoE/IV, hiệu chỉnh xác suất) và hệ thống độ đo đánh giá.
- **Chương 2 — Phân tích và tiền xử lý dữ liệu:** Mô tả chi tiết hai bộ dữ liệu, kết quả phân tích khám phá dữ liệu (EDA), quy trình làm sạch, kiến tạo đặc trưng đa bảng và chiến lược chia dữ liệu chống rò rỉ.
- **Chương 3 — Phương pháp đề xuất và xây dựng mô hình:** Trình bày kiến trúc ML Pipeline tổng thể, thiết kế mô hình Baseline Scorecard và các mô hình chính, chiến lược tối ưu siêu tham số, tối ưu ngưỡng theo chi phí và xây dựng Dashboard demo.
- **Chương 4 — Thực nghiệm và đánh giá kết quả:** Trình bày môi trường và kịch bản thực nghiệm, bảng đối sánh kết quả định lượng trên hai bộ dữ liệu, phân tích lỗi dự đoán, giải thích mô hình với SHAP và kiểm toán tính công bằng.

*(--- Ngắt sang trang mới ---)*

---

## CHƯƠNG 1: CƠ SỞ LÝ THUYẾT

### 1.1. Tổng quan bài toán đánh giá rủi ro tín dụng và các hướng tiếp cận liên quan
- **1.1.1. Khái niệm rủi ro tín dụng và chấm điểm tín dụng (Credit Scoring):**
  - Định nghĩa rủi ro tín dụng, phân biệt chấm điểm thẩm định hồ sơ vay (*Application Scoring*) và chấm điểm hành vi (*Behavioral Scoring*).
  - Vai trò của ước lượng xác suất vỡ nợ (*Probability of Default* — PD) trong quản trị rủi ro (khái niệm tổn thất kỳ vọng $EL = PD \times LGD \times EAD$ để làm rõ vì sao PD cần được hiệu chỉnh chuẩn xác chứ không chỉ xếp hạng đúng).
- **1.1.2. Các hướng tiếp cận tiêu biểu trong dự đoán rủi ro tín dụng:**
  - *Hướng tiếp cận thống kê truyền thống:* Hồi quy Logistic kết hợp phân giỏ (Binning) và mã hóa WoE tạo bảng điểm Credit Scorecard — chuẩn mực trong ngành ngân hàng nhờ tính tuyến tính, đơn điệu và dễ giải trình.
  - *Hướng tiếp cận cây quyết định tăng cường (Gradient Boosted Decision Trees — GBDT):* XGBoost, LightGBM, CatBoost — hướng tiếp cận thống trị trên dữ liệu dạng bảng không đồng nhất nhờ khả năng nắm bắt tương tác phi tuyến bậc cao và xử lý giá trị khuyết tự nhiên.
  - *Hướng tiếp cận Học sâu trên dữ liệu bảng (Deep Tabular Learning):* TabNet, FT-Transformer — nỗ lực đưa cơ chế biểu diễn và cơ chế chú ý (Attention) lên dữ liệu cấu trúc bảng; thảo luận ngắn gọn ưu/nhược điểm so với GBDT theo các nghiên cứu gần đây.

### 1.2. Các thuật toán Học máy sử dụng trong thực nghiệm
*(Mỗi thuật toán trình bày thống nhất theo 4 ý: Mô hình hóa toán học / Công thức dự đoán $\rightarrow$ Hàm mất mát & Điều chuẩn $\rightarrow$ Cơ chế huấn luyện/hoạt động $\rightarrow$ Ưu, nhược điểm trong bài toán tín dụng)*

- **1.2.1. Hồi quy Logistic (Logistic Regression) và quy đổi bảng điểm (Credit Scorecard):**
  - Công thức mô hình tuyến tính trên log-odds và hàm Sigmoid:
    $$P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}, \quad \ln\frac{p}{1-p} = \mathbf{w}^\top \mathbf{x} + b$$
  - Hàm mất mát **Weighted Binary Cross-Entropy (Log Loss)** kết hợp điều chuẩn $L_2$ (hoặc $L_1$) để tránh quá khớp và ổn định nghiệm khi các biến có tương quan.
  - Công thức tuyến tính quy đổi từ log-odds sang **Điểm tín dụng (Credit Score)** theo tham số `Base Score` ($P_0$), `Base Odds` ($\theta_0$) và `PDO` (*Points to Double the Odds*):
    $$\text{Score} = A - B \ln\left(\frac{p}{1-p}\right), \quad B = \frac{\text{PDO}}{\ln 2}, \quad A = P_0 + B \ln \theta_0$$
- **1.2.2. LightGBM (Light Gradient Boosting Machine):**
  - Nguyên lý Gradient Boosting cộng tính $F_M(\mathbf{x}) = \sum_{m=1}^M \eta f_m(\mathbf{x})$ và hàm mục tiêu xấp xỉ khai triển Taylor bậc hai (gradient $g_i$, hessian $h_i$ của hàm mất mát log-loss) kèm phạt độ phức tạp cây $\Omega(f_m)$.
  - Ba cải tiến cốt lõi giúp LightGBM xử lý hiệu quả hàng trăm nghìn hồ sơ và hàng trăm đặc trưng:
    1. *Histogram-based splitting* (rời rạc hóa đặc trưng liên tục thành các bin để giảm độ phức tạp tìm điểm chia).
    2. *Leaf-wise tree growth* (phát triển cây theo lá có mức giảm mất mát lớn nhất thay vì theo tầng level-wise, kèm giới hạn `max_depth` / `num_leaves`).
    3. *GOSS* (*Gradient-based One-Side Sampling*) và *EFB* (*Exclusive Feature Bundling*), cùng cơ chế tự động học nhánh rẽ mặc định cho giá trị khuyết (`NaN`).
- **1.2.3. Mạng học sâu chú ý tuần tự TabNet:**
  - Kiến trúc khối xử lý theo nhiều bước quyết định (*Decision Steps*): **Feature Transformer** (chia sẻ trọng số và riêng biệt theo bước, dùng GLU) và **Attentive Transformer**.
  - Cơ chế mặt nạ chú ý thưa $\mathbf{M}[i] = \text{ sparsemax}(P[i-1] \cdot h_i(\mathbf{a}[i-1]))$ giúp chọn lọc tập con đặc trưng quan trọng cho từng hồ sơ cụ thể.
  - Hàm mất mát phân loại nhị phân cộng với số hạng điều chuẩn độ thưa entropy $\mathcal{L}_{\text{sparse}}$ (hệ số $\lambda_{\text{sparse}}$).

### 1.3. Các kỹ thuật tiền xử lý đặc thù và bộ độ đo đánh giá
- **1.3.1. Các kỹ thuật tiền xử lý và hậu xử lý đặc thù trong rủi ro tín dụng:**
  - *Phân giỏ (Binning), Weight of Evidence (WoE) và Information Value (IV):*
    - Công thức tính $\text{WoE}_j = \ln\left(\frac{\%\text{Non-Event}_j}{\%\text{Event}_j}\right)$ (có làm trơn Laplace tránh chia cho 0) và $\text{IV} = \sum_j (\%\text{Non-Event}_j - \%\text{Event}_j) \times \text{WoE}_j$.
    - Bảng ngưỡng diễn giải sức mạnh dự báo của IV (Siddiqi: $<0.02$ không có giá trị dự báo; $0.02–0.1$ yếu; $0.1–0.3$ trung bình; $0.3–0.5$ mạnh; $>0.5$ nghi ngờ rò rỉ dữ liệu).
  - *Xử lý mất cân bằng lớp (Class Imbalance):* Đặt trọng số lớp (`class_weight` / `scale_pos_weight` / `sample_weight`) trong hàm mất mát so với các phương pháp lấy mẫu lại (SMOTE / Undersampling) — nhấn mạnh việc ưu tiên trọng số và hiệu chỉnh xác suất để không làm biến dạng cấu trúc dữ liệu thực.
  - *Hiệu chỉnh xác suất (Probability Calibration — Platt Scaling):* Lý do xác suất thô từ mô hình cây có trọng số lớp hoặc mạng nơ-ron bị lệch khỏi tỷ lệ vỡ nợ thực tế; công thức hồi quy Sigmoid một biến trên logit đầu ra và cách kiểm tra bằng **Reliability Curve**.
- **1.3.2. Bộ độ đo đánh giá mô hình (Evaluation Metrics):**
  - Giải thích **nghịch lý Accuracy** trên dữ liệu tín dụng (ví dụ: dự đoán tất cả không vỡ nợ vẫn đạt Accuracy ~92%–93,3% nhưng bỏ lọt 100% nợ xấu).
  - *Nhóm độ đo xếp hạng không phụ thuộc ngưỡng:*
    - **ROC-AUC** và **Hệ số Gini** ($\text{Gini} = 2 \times \text{ROC-AUC} - 1$).
    - **Thống kê KS (Kolmogorov-Smirnov):** $\text{KS} = \max_t |F_1(t) - F_0(t)|$ — độ tách biệt cực đại giữa hàm phân phối tích lũy của nhóm vỡ nợ và không vỡ nợ (chỉ số tiêu chuẩn trong ngân hàng).
    - **PR-AUC (Average Precision):** nhạy hơn ROC-AUC đối với lớp thiểu số (nhóm vỡ nợ).
  - *Nhóm độ đo chất lượng xác suất:* **Log Loss** và **Brier Score** ($\frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2$).
  - *Nhóm độ đo phân loại theo ngưỡng và chi phí nghiệp vụ:* **Confusion Matrix** (`TP, FP, TN, FN`), **Precision**, **Recall**, **F1-Score**, và hàm tổng chi phí sai lầm kỳ vọng $\mathcal{C}(\tau) = c_{\text{FN}} \cdot \text{FN}(\tau) + c_{\text{FP}} \cdot \text{FP}(\tau)$ (trong đó lỗi **FN** — cấp vay cho khách hàng vỡ nợ — gây thiệt hại gốc + lãi lớn hơn nhiều so với lỗi **FP** — từ chối nhầm khách hàng tốt).
  - *Công cụ giải thích mô hình:* Lý thuyết giá trị Shapley và **TreeSHAP** (nêu rõ tính chất cộng tính cục bộ trên không gian log-odds và lưu ý SHAP phản ánh đóng góp dự đoán của mô hình, không phải suy luận nhân quả).

---

## CHƯƠNG 2: PHÂN TÍCH VÀ TIỀN XỬ LÝ DỮ LIỆU
*(Tư liệu trích xuất từ `01_EDA.ipynb`, `02a_GiveMeSomeCredit_Preprocessing.ipynb`, `02b_HomeCredit_Preprocessing.ipynb` và `02c_HomeCredit_Application_Only.ipynb`)*

### 2.1. Mô tả nguồn dữ liệu, quy mô, thuộc tính và biến mục tiêu
- **2.1.1. Bộ dữ liệu 1 — Give Me Some Credit (GMSC):**
  - Nguồn gốc (Kaggle Competition), quy mô tập có nhãn **150.000 bản ghi** (kèm tập competition không nhãn 101.503 bản ghi), gồm **10 đặc trưng gốc** xoay quanh lịch sử quá hạn thanh toán (`30-59 days`, `60-89 days`, `90+ days`), tỷ lệ sử dụng hạn mức tín chấp (`RevolvingUtilizationOfUnsecuredLines`), tỷ lệ nợ trên thu nhập (`DebtRatio`), thu nhập hàng tháng (`MonthlyIncome`), tuổi (`age`), số khoản vay mở/bất động sản và số người phụ thuộc.
  - Biến mục tiêu: `SeriousDlqin2yrs` $\in \{0, 1\}$ — khách hàng quá hạn từ 90 ngày trở lên trong vòng 2 năm tiếp theo (tỷ lệ lớp dương `= 1` chiếm **~6,68%**).
- **2.1.2. Bộ dữ liệu 2 — Home Credit Default Risk (HCDR):**
  - Nguồn gốc (Home Credit Group trên Kaggle), quy mô tập hồ sơ chính có nhãn **307.511 bản ghi** (`application_train.csv`, 122 cột) liên kết với **6 bảng dữ liệu lịch sử quan hệ** qua khóa `SK_ID_CURR` / `SK_ID_BUREAU` / `SK_ID_PREV`:
    1. `bureau.csv` & `bureau_balance.csv` (lịch sử tín dụng tại các tổ chức tài chính khác từ Trung tâm tín dụng).
    2. `previous_application.csv` (các hồ sơ từng đăng ký vay trước đây tại Home Credit).
    3. `POS_CASH_balance.csv`, `installments_payments.csv`, `credit_card_balance.csv` (lịch sử số dư và hành vi trả góp/thẻ tín dụng hàng tháng).
  - Đưa vào **Sơ đồ quan hệ thực thể (ERD) giữa 7 bảng của Home Credit** *(tương ứng Hình 3.1 trong `01_EDA.ipynb`)*.
  - Biến mục tiêu: `TARGET` $\in \{0, 1\}$ — khách hàng gặp khó khăn thanh toán (trễ hạn nhiều hơn $X$ ngày trên ít nhất một trong $Y$ kỳ đầu của khoản vay; tỷ lệ lớp dương chiếm **~8,07%**).
- **2.1.3. So sánh đặc trưng hai bộ dữ liệu và nguyên tắc tách biệt:**
  - Lập bảng đối chiếu tổng quan giữa GMSC (ít biến, bảng đơn, tập trung tín dụng tiêu dùng Mỹ) và HCDR (nhiều biến định danh + nhân khẩu học + đa bảng quan hệ, tập trung nhóm khách hàng ít lịch sử ngân hàng).
  - Giải thích rõ nguyên tắc học thuật: **xử lý và huấn luyện hoàn toàn riêng biệt**, không gộp hai bộ dữ liệu do khác biệt về định nghĩa nhãn vỡ nợ, đơn vị tiền tệ, quần thể khách hàng và cấu trúc thuộc tính.

### 2.2. Phân tích khám phá dữ liệu (EDA)
*(Nhấn mạnh quy tắc: Thống kê sâu và phân tích tương quan theo nhãn chỉ thực hiện trên tập `Train` để tránh rò rỉ thông tin từ tập `Test`)*

- **2.2.1. Phân tích mất cân bằng lớp (Class Imbalance):**
  - Biểu đồ so sánh phân bố nhãn `0` và `1` trên hai bộ dữ liệu *(Hình 3.2 từ `01_EDA.ipynb`)*: tỷ lệ âm/dương xấp xỉ **14 : 1** ở GMSC và **11,4 : 1** ở HCDR $\rightarrow$ hệ quả trực tiếp lên việc chọn hàm mất mát, độ đo PR-AUC/KS và lựa chọn ngưỡng quyết định.
- **2.2.2. Phân tích dữ liệu khuyết thiếu (Missing Values):**
  - *Trên GMSC:* Khuyết tại `MonthlyIncome` (~19,8%) và `NumberOfDependents` (~2,6%); kiểm tra xem tỷ lệ vỡ nợ ở nhóm không kê khai thu nhập có khác biệt với nhóm có kê khai hay không (khuyết không hoàn toàn ngẫu nhiên — MNAR).
  - *Trên HCDR:* Khuyết diện rộng (tới >50%–69%) ở nhóm thuộc tính diện tích/kết cấu nhà ở và khuyết có ý nghĩa nghiệp vụ cao ở các điểm tín dụng ngoại sinh `EXT_SOURCE_1`, `EXT_SOURCE_3` *(Hình 3.4 từ `01_EDA.ipynb`)*.
- **2.2.3. Phát hiện giá trị ngoại lai và mã dị biệt (Outliers & Sentinel Codes):**
  - *Trên GMSC:*
    - Các mã đặc biệt `96` và `98` xuất hiện trong 3 cột đếm số lần quá hạn (`NumberOfTime30-59DaysPastDueNotWorse`, `60-89`, `90DaysLate`), làm méo trung bình và phương sai nếu coi là số lần trễ thực tế.
    - `RevolvingUtilizationOfUnsecuredLines` và `DebtRatio` có các giá trị cực đoan lớn gấp hàng nghìn lần mức thông thường; cá biệt `age = 0`.
  - *Trên HCDR:*
    - Giá trị mã hóa đặc biệt `DAYS_EMPLOYED = 365243` (~1.000 năm dương) đại diện cho nhóm nghỉ hưu/không đi làm (chiếm ~18% hồ sơ).
    - Phân phối lệch phải mạnh ở các biến thu nhập (`AMT_INCOME_TOTAL`) và giá trị khoản vay (`AMT_CREDIT`).
- **2.2.4. Phân bố đặc trưng trọng yếu và tương quan với biến mục tiêu:**
  - Phân tích sự dịch chuyển phân phối theo nhãn vỡ nợ: tỷ lệ sử dụng hạn mức tín dụng ở GMSC *(Hình 3.3)* và điểm `EXT_SOURCE_3` ở HCDR *(Hình 3.5)*.
  - Ma trận tương quan Pearson / Spearman giữa các nhóm biến: hiện tượng đồng tuyến mạnh giữa 3 biến trễ hạn khi chưa tách mã `96/98` (GMSC), và đồng tuyến giữa `AMT_CREDIT`, `AMT_GOODS_PRICE`, `AMT_ANNUITY` (HCDR).

### 2.3. Làm sạch, biến đổi đặc trưng và chiến lược chia tập chống rò rỉ dữ liệu
- **2.3.1. Chiến lược chia tập Train / Validation / Test và nguyên tắc chống rò rỉ (Data Leakage Prevention):**
  - Thiết lập chia phân tầng (**Stratified Split**) cố định `random_state = 42` với tỷ lệ **60% Train / 20% Validation / 20% Test** ngay trước mọi bước biến đổi học tham số:
    - *Give Me Some Credit:* `Train` = 89.998 | `Validation` = 30.002 | `Test` = 30.000.
    - *Home Credit Default Risk:* `Train` = 184.506 | `Validation` = 61.502 | `Test` = 61.503.
  - Bảng phân định ranh giới sử dụng từng tập và cơ chế lưu tham số khớp từ `Train` (`numeric_fit.csv`, `woe_bins.csv`, `iv.csv`) để áp sang `Validation` và `Test`.
- **2.3.2. Làm sạch dữ liệu và kiến tạo đặc trưng (Feature Engineering):**
  - *Quy trình cho Give Me Some Credit (`02a`):*
    - Tạo cờ báo thiếu (`is_missing`) và cờ mã đặc biệt `96/98` trước khi thay thế/impute; xử lý `age <= 0`.
    - Kiến tạo các đặc trưng nghiệp vụ dẫn xuất: tổng số lần trễ hạn mọi kỳ, tỷ số trễ hạn nghiêm trọng, thu nhập ước tính sau nợ, thu nhập bình quân trên số người phụ thuộc...
  - *Quy trình cho Home Credit Default Risk (`02b` và phương án dự phòng `02c`):*
    - Trên bảng chính: thay `DAYS_EMPLOYED = 365243` bằng `NaN` kèm cờ `DAYS_EMPLOYED_ANOM`; tạo các tỷ số tài chính cốt lõi (`CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_TERM`, `DAYS_EMPLOYED_PERCENT`, tổ hợp trung bình/tích các biến `EXT_SOURCE_1/2/3`).
    - Tổng hợp đặc trưng đa bảng (*Multi-table Aggregation*) theo khóa `SK_ID_CURR`: thống kê số khoản vay đang hoạt động/đã đóng, tỷ lệ nợ quá hạn tại `bureau`; tỷ lệ hồ sơ bị từ chối trong `previous_application`; hành vi trả chậm/trả thiếu trong `installments_payments`, `POS_CASH_balance` và `credit_card_balance`.
    - Ghi chú rõ phương án đối chứng chỉ dùng bảng hồ sơ chính (`02c` — *application-only*) khi giới hạn tài nguyên tính toán.
- **2.3.3. Tạo ba hệ biểu diễn đặc trưng chuyên biệt cho từng họ mô hình:**
  1. `raw.csv` / `features.csv.gz`: giữ nguyên giá trị thiếu tự nhiên và đặc trưng đã kiến tạo cho **LightGBM**.
  2. `numeric.csv(.gz)`: cắt ngưỡng ngoại lai (Winsorization theo phân vị trên `Train`), điền khuyết (Median/Mode fit trên `Train`), mã hóa biến phân loại cho **TabNet** và các mô hình yêu cầu ma trận số đầy đủ.
  3. `woe.csv(.gz)` + `sample_weight.csv`: phân giỏ trên `Train`, biến đổi sang giá trị **WoE**, sàng lọc biến theo ngưỡng **IV** cho mô hình **Logistic Regression Credit Scorecard**.

---

## CHƯƠNG 3: PHƯƠNG PHÁP ĐỀ XUẤT VÀ XÂY DỰNG MÔ HÌNH
*(Tư liệu trích xuất từ `03a_Logistic_WoE_Credit_Scorecard.ipynb`, `03b-light-gbm.ipynb`, `05_Advanced_XAI_Calibration_Fairness.ipynb` và `07_Dashboard_Export.ipynb`)*

### 3.1. Kiến trúc quy trình tổng thể (End-to-End ML Pipeline)
- **3.1.1. Sơ đồ khối kiến trúc tổng thể:**
  - Vẽ sơ đồ luồng (Flowchart) 5 tầng: **(1) Dữ liệu thô 2 bộ độc lập** $\rightarrow$ **(2) Stratified Split (60/20/20)** $\rightarrow$ **(3) Nhánh tiền xử lý & Feature Engineering khớp riêng trên Train (`WoE` / `Raw-Features` / `Numeric`)** $\rightarrow$ **(4) Huấn luyện 3 họ mô hình + Hiệu chỉnh Platt & Tối ưu ngưỡng trên Validation** $\rightarrow$ **(5) Đánh giá cuối trên Test, Giải thích SHAP, Kiểm toán Fairness & Xuất Dashboard**.
- **3.1.2. Quản lý Artifact và kiểm soát chất lượng giữa các giai đoạn:**
  - Thiết kế lưu trữ tuần tự qua `.joblib`, `.csv(.gz)` và tệp siêu dữ liệu `*_registry.json` (lưu danh sách đặc trưng, siêu tham số, random seed, ngưỡng quyết định, điểm CV/Validation) giúp đảm bảo tái lập 100% và chặn sai lệch schema trước khi huấn luyện.

### 3.2. Thiết kế mô hình cơ sở (Baseline) và các mô hình chính
- **3.2.1. Mô hình cơ sở (Baseline) — Logistic Regression + WoE Credit Scorecard (`03a`):**
  - Thiết kế bộ mã hóa **Fold-safe WoE Encoder**: trong quá trình Stratified $K$-Fold Cross-Validation trên tập `Train`, ranh giới bin và giá trị WoE/IV được tính lại hoàn toàn bên trong từng fold train rồi mới ánh xạ sang fold validation, loại bỏ triệt để hiện tượng rò rỉ thông tin mục tiêu qua phép WoE.
  - Chọn lọc đặc trưng theo IV và kiểm tra tính ổn định phân phối qua chỉ số PSI giữa các tập.
  - Huấn luyện Logistic Regression có trọng số/điều chuẩn và xây dựng bảng quy đổi **Credit Scorecard** hoàn chỉnh (điểm cơ sở và điểm cộng/trừ cho từng khoảng giá trị đặc trưng).
- **3.2.2. Mô hình chính — LightGBM trên không gian đặc trưng đầy đủ (`03b`):**
  - Lý giải việc lựa chọn LightGBM làm mô hình chủ lực: khai thác trực tiếp hàng trăm đặc trưng tổng hợp đa bảng ở Home Credit, tự động học hướng rẽ tối ưu cho các giá trị `NaN` mang hàm ý tín dụng, bắt được quan hệ phi ngưỡng (như sự bùng nổ rủi ro khi tỷ lệ sử dụng thẻ vượt 80%–100%).
  - Cấu hình hàm mục tiêu `binary` log-loss và xử lý mất cân bằng lớp trên tập `Train` (so sánh phương án trọng số lớp / `scale_pos_weight` và không dùng trọng số kết hợp dịch ngưỡng).
- **3.2.3. Mô hình học sâu đối sánh — TabNet (`05`):**
  - Thiết kế pipeline đưa dữ liệu `numeric` (chọn lọc top đặc trưng theo thông tin trên `Train` để kiểm soát chi phí bộ nhớ, huấn luyện với giới hạn tài nguyên xác định) vào kiến trúc TabNet nhằm kiểm chứng hiệu quả của Deep Tabular Learning đối diện với GBDT truyền thống trên bài toán tín dụng.

### 3.3. Chiến lược tối ưu siêu tham số, chống quá khớp và triển khai Demo
- **3.3.1. Tối ưu siêu tham số và các cơ chế chống quá khớp (Overfitting Prevention):**
  - Sử dụng **Stratified $K$-Fold Cross-Validation** trên tập `Train` kết hợp đánh giá trên tập `Validation` để lựa chọn cấu hình siêu tham số (tốc độ học `learning_rate`, số lá `num_leaves`, độ sâu tối đa `max_depth`, số mẫu tối thiểu mỗi lá `min_child_samples`, tỷ lệ lấy mẫu hàng/cột `subsample`, `colsample_bytree`, hệ số điều chuẩn `reg_alpha`, `reg_lambda` cho LightGBM; hệ số điều chuẩn $C$ cho Logistic Regression; `n_d`, `n_a`, `n_steps`, `lambda_sparse` cho TabNet).
  - Áp dụng **Early Stopping** dựa trên tập `Validation` độc lập để tự động dừng tại vòng lặp tối ưu.
- **3.3.2. Hiệu chỉnh xác suất (Platt Scaling) và tối ưu ngưỡng quyết định theo chi phí:**
  - Chia tập `Validation` thành các phần con độc lập (Stratified sub-splits) trong thực nghiệm nâng cao (`05`): một phần dùng cho Early Stopping, một phần dùng để khớp bộ hiệu chỉnh xác suất **Platt Scaling**, và một phần riêng để quét tìm **ngưỡng quyết định tối ưu $\tau^*$** cực tiểu hóa hàm chi phí nghiệp vụ giả định $\text{Cost} = 5 \times \text{FN} + 1 \times \text{FP}$ (hoặc cực đại hóa F1 / KS tùy kịch bản).
  - Nhấn mạnh ưu điểm phương pháp luận: việc tách riêng các phần trên Validation ngăn ngừa hiện tượng quá khớp ngưỡng cắt và tuyệt đối không đụng tới tập `Test`.
- **3.3.3. Triển khai giao diện Demo tra cứu cục bộ (Local HTML Dashboard):**
  - Mô tả kiến trúc ứng dụng tĩnh `dashboard/index.html` nhận dữ liệu JSON/JS xuất từ `07_Dashboard_Export.ipynb` (chạy trực tiếp trên trình duyệt không cần backend server).
  - Các chức năng chính của Demo *(kèm ảnh chụp màn hình giao diện)*:
    1. Bảng và biểu đồ đối sánh hiệu năng giữa các mô hình trên hai bộ dữ liệu.
    2. Biểu đồ đường cong hiệu chỉnh xác suất (*Reliability Curve*).
    3. Bộ lọc kiểm toán độ công bằng (*Fairness Audit*) theo nhóm nhân khẩu học.
    4. Tra cứu từng hồ sơ khách hàng trong tập `Test`: hiển thị xác suất vỡ nợ đã hiệu chỉnh, quyết định phê duyệt/từ chối mô phỏng theo ngưỡng chi phí và Top 3 yếu tố SHAP thúc đẩy/kìm hãm rủi ro, hỗ trợ xuất báo cáo CSV.

---

## CHƯƠNG 4: THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ
*(Tư liệu trích xuất từ `03a`, `03b`, `04`, `05`, `06` và các tệp CSV/hình ảnh trong thư mục `reports/`)*

### 4.1. Môi trường thực nghiệm
- **4.1.1. Cấu hình phần cứng và hệ điều hành:** Nêu rõ thông số máy chạy thực nghiệm (CPU, dung lượng RAM, GPU nếu có, hệ điều hành Linux).
- **4.1.2. Phần mềm, thư viện và thiết lập tái lập (Reproducibility):**
  - Lập bảng phiên bản Python và các thư viện cốt lõi: `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `pytorch-tabnet`, `shap`, `matplotlib`, `seaborn`, `joblib`.
  - Quy ước cố định hạt giống ngẫu nhiên `random_state = 42` trên mọi công đoạn từ chia dữ liệu, tạo fold CV đến khởi tạo mô hình.

### 4.2. Kịch bản thực nghiệm và bảng so sánh định lượng giữa các mô hình
- **4.2.1. Thiết kế các kịch bản thực nghiệm:**
  - *Kịch bản 1:* Đánh giá mô hình cơ sở **Logistic Regression + WoE Scorecard** trên cả hai bộ dữ liệu (kèm đánh giá độ ổn định qua Bootstrap CI và PSI).
  - *Kịch bản 2:* Huấn luyện và tinh chỉnh siêu tham số cho **LightGBM** (so sánh cấu hình mặc định vs. cấu hình sau tuning / cân bằng trọng số).
  - *Kịch bản 3:* Đối sánh **LightGBM** và **TabNet** kết hợp hiệu chỉnh xác suất **Platt Scaling** và chọn ngưỡng tối ưu theo tỷ lệ chi phí $\text{FN} = 5 \times \text{FP}$.
- **4.2.2. Kết quả định lượng trên Bộ dữ liệu 1 — Give Me Some Credit:**
  - Lập bảng tổng hợp kết quả trên tập `Test` (30.000 hồ sơ) của 3 mô hình theo các chỉ số: `ROC-AUC`, `Gini`, `KS`, `PR-AUC`, `Brier Score` (sau hiệu chỉnh), `Precision`, `Recall`, `F1-Score` và `Tổng chi phí quy đổi`.
  - Minh họa bằng biểu đồ đường cong ROC, Precision-Recall, KS và Reliability Curve *(từ `reports/scorecard/figures/`, `reports/lightgbm/figures/` và `reports/advanced/figures/`)*.
  - Nhận xét định lượng: LightGBM đạt năng lực phân tách dẫn đầu (`ROC-AUC` $\approx 0.8566$, `PR-AUC` $\approx 0.3794$, `Brier` sau Platt $\approx 0.0498$), vượt qua TabNet (`ROC-AUC` $\approx 0.8464$, `PR-AUC` $\approx 0.3534$) và cải thiện rõ rệt so với Baseline tuyến tính nhờ nắm bắt các tương tác phi tuyến giữa tần suất trễ hạn và mức sử dụng hạn mức.
- **4.2.3. Kết quả định lượng trên Bộ dữ liệu 2 — Home Credit Default Risk:**
  - Lập bảng tổng hợp kết quả trên tập `Test` (61.503 hồ sơ) của các mô hình theo cùng hệ độ đo chuẩn.
  - Minh họa biểu đồ đường cong ROC, PR, KS và Reliability Curve tương ứng.
  - Nhận xét định lượng: Phân tích vì sao khoảng cách giữa **LightGBM** (`ROC-AUC` $\approx 0.7719$, `PR-AUC` $\approx 0.2650$, `Brier` $\approx 0.0667$) và **TabNet** (trong điều kiện giới hạn mẫu/đặc trưng chỉ đạt `ROC-AUC` $\approx 0.6336$) mở rộng mạnh trên Home Credit — chứng minh ưu thế vượt trội của GBDT trên dữ liệu bảng nhiều chiều, không đồng nhất và nhiều giá trị thiếu.
- **4.2.4. Thảo luận đối chiếu xuyên bộ dữ liệu (Cross-Dataset Analysis):**
  - Giải thích nguyên nhân hiệu năng dự báo trên *Give Me Some Credit* cao hơn *Home Credit*: GMSC chứa trực tiếp các biến hành vi quá hạn gần nhất mang tín hiệu rất mạnh, trong khi HCDR hướng tới phân khúc khách hàng mỏng lịch sử tín dụng (thin-file), phụ thuộc nhiều vào điểm ngoại sinh và đặc trưng nhân khẩu học/hồ sơ vay phức tạp hơn.
  - Đánh giá sự đánh đổi giữa **Hiệu năng dự báo** (LightGBM dẫn đầu) — **Khả năng diễn giải thành bảng điểm quy chuẩn** (Logistic WoE Scorecard) — **Chi phí tính toán** (TabNet tốn thời gian huấn luyện hơn nhưng chưa vượt qua GBDT).

### 4.3. Phân tích lỗi và giải thích mô hình
- **4.3.1. Phân tích Ma trận nhầm lẫn (Confusion Matrix) và tối ưu ngưỡng quyết định:**
  - Trình bày Confusion Matrix trên tập `Test` và đồ thị biến thiên Precision / Recall / F1 / Chi phí theo ngưỡng cắt $\tau$ *(từ `*_threshold_and_cm.png`)*.
  - So sánh ngưỡng mặc định $\tau = 0.50$ (Recall lớp vỡ nợ rất thấp, bỏ lọt phần lớn khách hàng rủi ro) với ngưỡng tối ưu theo chi phí $\text{FN} = 5 \times \text{FP}$ (tăng mạnh Recall để thu hồi nợ xấu, chấp nhận tăng có kiểm soát số ca FP).
  - **Mổ xẻ các ca dự đoán sai điển hình (Case-level Error Analysis):**
    - *Nhóm False Negative (FN — Dự đoán an toàn nhưng thực tế vỡ nợ):* Ví dụ hồ sơ chưa từng có lịch sử trễ hạn trước đó (`0` lần quá hạn, điểm `EXT_SOURCE` trung bình khá) nhưng vỡ nợ đột ngột do cú sốc tài chính không phản ánh trong dữ liệu quá khứ.
    - *Nhóm False Positive (FP — Dự đoán rủi ro cao nhưng thực tế vẫn trả nợ tốt):* Ví dụ hồ sơ có tỷ lệ sử dụng hạn mức cao hoặc từng trễ hạn nhẹ `30-59 ngày` trong quá khứ, hoặc khách hàng trẻ tuổi / lịch sử tín dụng ngắn khiến mô hình chấm xác suất rủi ro vượt ngưỡng cắt.
- **4.3.2. Giải thích mô hình toàn cục và cục bộ (Feature Importance & SHAP):**
  - *Giải thích toàn cục (Global Explainability):* Đối chiếu biểu đồ Gain Feature Importance của LightGBM, trọng số điểm thành phần của Scorecard và biểu đồ **SHAP Beeswarm / Summary Plot** *(từ `*_shap_summary.png`)*:
    - Trên *Give Me Some Credit*: `RevolvingUtilizationOfUnsecuredLines`, nhóm tần suất quá hạn (`30-59`, `90+`, `60-89 days`), `age` và `DebtRatio` đóng vai trò chi phối.
    - Trên *Home Credit*: nhóm `EXT_SOURCE_2`, `EXT_SOURCE_3`, `EXT_SOURCE_1`, kỳ hạn/tỷ lệ trả góp khoản vay, tuổi (`DAYS_BIRTH`), thâm niên làm việc (`DAYS_EMPLOYED`) và lịch sử tín dụng quá khứ là các nhân tố quyết định.
  - *Giải thích cục bộ từng hồ sơ (Local Explainability):* Trích xuất 2–3 hồ sơ thực tế từ tập `Test` (`*_individual_explanations.csv`), phân tích chiều hướng tác động tăng/giảm log-odds rủi ro của Top 3 đặc trưng lớn nhất. Nhắc lại lưu ý học thuật: giá trị SHAP giải thích đóng góp trên log-odds của mô hình trước bước Platt Scaling và không mang ý nghĩa quan hệ nhân quả.
- **4.3.3. Kiểm toán độ công bằng theo nhóm (Fairness Audit — mở rộng chuyên sâu):**
  - Tóm tắt kết quả phân tích tỷ lệ phê duyệt mô phỏng, TPR, FPR và Brier Score theo nhóm tuổi (`age_group`), giới tính (`gender`) và xếp hạng vùng (`region_rating`) trên tập `Test` *(từ `reports/advanced/*_fairness*.csv` và biểu đồ fairness)*.
  - Thảo luận khách quan: sự chênh lệch tỷ lệ phê duyệt giữa nhóm khách hàng trẻ tuổi và lớn tuổi phản ánh sự khác biệt về tỷ lệ vỡ nợ cơ sở trong dữ liệu lịch sử; kiểm toán giúp nhận diện nguy cơ thiên lệch trước khi ứng dụng thực tế.

---

## KẾT LUẬN
*(Không đánh số chương; bắt đầu ở trang mới; độ dài 2–3 trang)*

1. **Tổng kết các kết quả đạt được (đối chiếu trực tiếp với mục tiêu ở phần Mở đầu):**
   - Đã xây dựng hoàn chỉnh quy trình Học máy đầu-cuối chống rò rỉ dữ liệu trên **hai bộ dữ liệu rủi ro tín dụng độc lập** với quy mô tổng cộng hơn 457.000 hồ sơ có nhãn.
   - Đã triển khai và đối sánh ba hướng tiếp cận đại diện: mô hình chuẩn ngân hàng (**Logistic Regression + Fold-safe WoE Scorecard**), mô hình cây tăng cường (**LightGBM**) và mô hình học sâu trên dữ liệu bảng (**TabNet**). Khẳng định thực nghiệm rằng LightGBM đạt hiệu quả phân tách rủi ro cao nhất trên cả hai bộ dữ liệu, trong khi Logistic WoE Scorecard giữ ưu thế về tính minh bạch và khả năng quy đổi trực tiếp ra thang điểm tín dụng.
   - Đã giải quyết trọn vẹn bài toán ra quyết định trên dữ liệu mất cân bằng thông qua hiệu chỉnh xác suất **Platt Scaling**, tối ưu ngưỡng cắt theo chi phí bất đối xứng FN/FP, giải thích mô hình ở cả mức toàn cục lẫn từng cá thể bằng **SHAP**, kiểm toán công bằng theo nhóm nhân khẩu học và đóng gói kết quả lên **Dashboard HTML** trực quan.
2. **Hạn chế còn tồn tại của đề tài:**
   - *Về dữ liệu và thiên lệch chọn mẫu:* Dữ liệu chỉ phản ánh các hồ sơ đã được duyệt vay trong quá khứ (*Selection Bias*), chưa giải quyết được bài toán suy luận cho nhóm hồ sơ đã bị từ chối (*Reject Inference*) và thiếu thông tin biến động kinh tế vĩ mô theo thời gian (*Out-of-Time validation*).
   - *Về tài nguyên huấn luyện mô hình sâu:* Thực nghiệm TabNet (và phương án dự phòng *application-only* trên Home Credit) bị giới hạn về kích thước mẫu huấn luyện và số lượng đặc trưng để phù hợp với tài nguyên phần cứng cục bộ, do đó chưa khai thác hết tiềm năng của kiến trúc Deep Tabular trên toàn bộ dữ liệu lớn.
   - *Về hàm chi phí nghiệp vụ:* Ngưỡng quyết định hiện đang dựa trên tỷ lệ chi phí giả định cố định ($\text{FN} = 5 \times \text{FP}$), chưa gắn với số tiền vay cụ thể (*Exposure at Default* — EAD) và tỷ lệ thu hồi nợ (*Loss Given Default* — LGD) của từng hợp đồng.
3. **Hướng phát triển tiếp theo:**
   - Mở rộng tối ưu ngưỡng quyết định phụ thuộc theo từng khoản vay (*Instance-dependent Cost-sensitive Learning*) dựa trên giá trị khoản vay `AMT_CREDIT` và lãi suất kỳ vọng.
   - Thử nghiệm và tinh chỉnh sâu hơn các họ mô hình dữ liệu bảng hiện đại như **CatBoost**, **XGBoost**, **FT-Transformer** hoặc kết hợp **Stacking Ensemble** giữa Logistic Scorecard và GBDT với công cụ tối ưu Bayesian (**Optuna**) trên toàn bộ không gian đặc trưng đa bảng.
   - Nghiên cứu kỹ thuật *Reject Inference*, kiểm định độ trôi dạt phân phối theo thời gian (*Out-of-Time PSI monitoring*) và áp dụng các ràng buộc giảm thiểu thiên lệch công bằng (*Fairness-aware Post-processing*).

---

## DANH MỤC TÀI LIỆU THAM KHẢO
*(Chia rõ thành 3 nhóm riêng biệt, sắp xếp theo thứ tự bảng chữ cái trong từng nhóm và thống nhất định dạng trích dẫn IEEE hoặc APA xuyên suốt báo cáo)*

### 1. Tài liệu tiếng Việt
- [1] Giáo trình / Bài giảng học phần **Học máy (Machine Learning)** của giảng viên hướng dẫn và tài liệu tham khảo chính thức của bộ môn *(điền tên tác giả, trường, năm xuất bản theo đúng tài liệu lớp học)*.
- [2] Nguyễn Văn A *(ví dụ tài liệu ngân hàng trong nước nếu nhóm có trích dẫn)*, *Quản trị rủi ro tín dụng tại các ngân hàng thương mại theo hiệp ước Basel II/III*, NXB Tài chính / Thống kê, ...

### 2. Tài liệu tiếng Anh
- [3] S. Arik and T. Pfister, "TabNet: Attentive Interpretable Tabular Learning," in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 35, no. 8, pp. 6679–6687, 2021.
- [4] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, pp. 507–520, 2022.
- [5] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems (NIPS)*, vol. 30, pp. 3146–3154, 2017.
- [6] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems (NIPS)*, vol. 30, pp. 4765–4774, 2017.
- [7] J. C. Platt, "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods," in *Advances in Large Margin Classifiers*, MIT Press, pp. 61–74, 1999.
- [8] N. Siddiqi, *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards*, 2nd ed. Hoboken, NJ, USA: John Wiley & Sons, 2017.
- [9] L. C. Thomas, J. N. Crook, and D. B. Edelman, *Credit Scoring and Its Applications*, 2nd ed. Philadelphia, PA, USA: SIAM, 2017.

### 3. Website tham khảo
- [10] Kaggle Competition, *Give Me Some Credit Dataset*. Truy cập tại: `https://www.kaggle.com/competitions/GiveMeSomeCredit/data` (Ngày truy cập: .../.../2026).
- [11] Home Credit Group & Kaggle, *Home Credit Default Risk Competition Dataset*. Truy cập tại: `https://www.kaggle.com/competitions/home-credit-default-risk/data` (Ngày truy cập: .../.../2026).
- [12] Microsoft Corporation, *LightGBM Official Documentation*. Truy cập tại: `https://lightgbm.readthedocs.io/` (Ngày truy cập: .../.../2026).
- [13] Scikit-learn Developers, *Scikit-learn: Machine Learning in Python — User Guide (Calibration & Metrics)*. Truy cập tại: `https://scikit-learn.org/stable/user_guide.html` (Ngày truy cập: .../.../2026).
- [14] S. M. Lundberg, *SHAP (SHapley Additive exPlanations) Official Documentation*. Truy cập tại: `https://shap.readthedocs.io/` (Ngày truy cập: .../.../2026).

---

## PHỤ LỤC (NẾU CÓ)
*(Đặt ở cuối cùng của báo cáo để không làm gián đoạn mạch đọc của 4 chương chính)*

- **Phụ lục A — Từ điển dữ liệu và danh sách thuộc tính chi tiết:**
  - *Bảng A.1:* Mô tả toàn bộ 10 thuộc tính gốc và các đặc trưng dẫn xuất của bộ dữ liệu *Give Me Some Credit*.
  - *Bảng A.2:* Mô tả nhóm thuộc tính chính của bảng `application_train.csv` và tóm tắt các trường tổng hợp từ 6 bảng lịch sử của bộ dữ liệu *Home Credit Default Risk*.
- **Phụ lục B — Bảng điểm tín dụng chi tiết (Credit Scorecard Table) và bảng xếp hạng IV:**
  - Bảng giá trị Information Value (IV) của các đặc trưng hàng đầu trên tập `Train`.
  - Bảng quy đổi điểm Scorecard mẫu (Khoảng chia Bin $\rightarrow$ Giá trị WoE $\rightarrow$ Điểm thành phần) sinh từ `03a_Logistic_WoE_Credit_Scorecard.ipynb`.
- **Phụ lục C — Cấu hình siêu tham số chi tiết của các mô hình thực nghiệm:**
  - Bảng đối chiếu toàn bộ không gian tìm kiếm và cấu hình siêu tham số cuối cùng được lưu trong `models/*_registry.json` cho Logistic Regression, LightGBM và TabNet.
- **Phụ lục D — Cấu trúc mã nguồn, hướng dẫn tái lập thực nghiệm và kho lưu trữ:**
  - Đường dẫn kho lưu trữ mã nguồn GitHub của Nhóm 14 và sơ đồ ánh xạ thứ tự chạy hệ thống Notebook (`01_EDA.ipynb` $\rightarrow$ `02a/02b/02c` $\rightarrow$ `03a/03b` $\rightarrow$ `04` $\rightarrow$ `05` $\rightarrow$ `06` $\rightarrow$ `07_Dashboard_Export.ipynb`) kèm hướng dẫn mở giao diện `dashboard/index.html`.

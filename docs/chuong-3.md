# CHƯƠNG 3: PHƯƠNG PHÁP ĐỀ XUẤT VÀ XÂY DỰNG MÔ HÌNH

Dựa trên cơ sở lý thuyết ở Chương 1 và hệ thống dữ liệu đã được làm sạch, phân chia chống rò rỉ ở Chương 2, chương này trình bày kiến trúc quy trình Học máy tổng thể của đề tài, đi sâu vào cách thiết kế mô hình cơ sở (*Baseline*) cùng các mô hình thực nghiệm chính, đồng thời làm rõ chiến lược kiểm định chéo, tối ưu siêu tham số, hiệu chỉnh xác suất, lựa chọn ngưỡng quyết định theo chi phí và kiến trúc triển khai ứng dụng Demo tra cứu cục bộ. Toàn bộ thiết kế phương pháp được đối chiếu trực tiếp từ các notebook `03a_Logistic_WoE_Credit_Scorecard.ipynb`, `03b-light-gbm.ipynb`, `05_Advanced_XAI_Calibration_Fairness.ipynb`, `07_Dashboard_Export.ipynb` và giao diện `dashboard/index.html`.

---

## 3.1. Kiến trúc quy trình tổng thể (ML Pipeline)

### 3.1.1. Sơ đồ luồng xử lý đầu – cuối (End-to-End ML Pipeline)

Quy trình phương pháp luận của đề tài được thiết kế theo kiến trúc phân tầng một chiều, tách biệt rõ ranh giới giữa giai đoạn phát triển mô hình (*Model Development* trên tập `Train` và `Validation`) với giai đoạn đánh giá độc lập cuối cùng (*Final Evaluation* trên tập `Test`). Cấu trúc tổng thể của hệ thống được sơ đồ hóa tại Hình 3.1 và vận hành qua năm tầng xử lý nối tiếp nhau:

```mermaid
flowchart TD
    A["Dữ liệu thô 2 bộ độc lập<br/>(Give Me Some Credit & Home Credit Default Risk)"] --> B["Kiểm định chất lượng & Chia tập chống rò rỉ (SEED = 42)<br/>Train (~60%) | Validation (~20%) | Test (~20%, khóa độc lập)"]
    B --> C1["Biểu diễn gốc / tổng hợp<br/>(raw.csv / features.csv.gz)"]
    B --> C2["Biểu diễn số hóa đầy đủ<br/>(numeric.csv / numeric.csv.gz)"]
    B --> C3["Trọng số lớp tập Train<br/>(sample_weight.csv)"]

    C1 --> D1["Nhánh 1 — Baseline (03a)<br/>Fold-safe WoE + Logistic Regression<br/>& Quy đổi bảng điểm Scorecard"]
    C2 --> D2["Nhánh 2 — Mô hình chính (03b)<br/>LightGBM có trọng số mẫu<br/>& Khử độ lệch log-odds tiên nghiệm"]
    C3 --> D2
    C2 --> D3["Nhánh 3 — Đối sánh nâng cao (05)<br/>LightGBM & TabNet (StandardScaler)<br/>trên cùng mặt bằng hậu hiệu chỉnh"]

    D1 --> E["Tầng Hậu xử lý chỉ trên Validation<br/>• Hiệu chỉnh xác suất (Platt / Isotonic / Prior Shift)<br/>• Tối ưu ngưỡng quyết định theo chi phí (5·FN + 1·FP)"]
    D2 --> E
    D3 --> E

    E --> F["Đánh giá khóa cuối một lần trên tập Test<br/>• Bộ độ đo: ROC-AUC, Gini, KS, PR-AUC, Brier, LogLoss, F1, Chi phí<br/>• Phân tích lỗi (FN/FP), Giải thích TreeSHAP & Kiểm toán Fairness"]
    F --> G["Xuất dữ liệu tĩnh (07) & Giao diện Demo cục bộ<br/>RiskLab HTML Dashboard (dashboard/index.html)"]
```

*Hình 3.1. Kiến trúc quy trình Học máy đầu – cuối (End-to-End ML Pipeline) áp dụng độc lập trên từng bộ dữ liệu của đề tài.*

1. **Tầng cổng kiểm soát chất lượng dữ liệu (*Data Quality Gate*):** Trước khi bất kỳ thuật toán nào bắt đầu huấn luyện, dữ liệu nạp vào phải vượt qua các chốt kiểm tra tự động: đối chiếu khớp tuyệt đối số bản ghi từng tập với tệp kiểm kê `summary.json`, xác nhận tính duy nhất của khóa định danh (`row_id` hoặc `SK_ID_CURR`), kiểm tra không giao nhau về khóa giữa ba tập có nhãn, xác minh miền nhãn nhị phân $\{0, 1\}$ và chặn mọi giá trị không hữu hạn (`NaN`, $\pm\infty$) đối với luồng đầu vào số hóa `numeric`.
2. **Tầng điều phối biểu diễn đầu vào theo họ thuật toán:** Thay vì ép mọi thuật toán dùng chung một ma trận đặc trưng duy nhất, pipeline phân phối bản `raw.csv` / `features.csv.gz` cho nhánh mô hình bảng điểm để học lại phân giỏ WoE trong từng fold kiểm định chéo, đồng thời phân phối bản `numeric.csv(.gz)` kèm `sample_weight.csv` cho nhánh cây quyết định tăng cường và mạng học sâu bảng.
3. **Tầng huấn luyện ba nhánh mô hình bổ trợ nhau:** Kết hợp mô hình tuyến tính quy chuẩn ngành ngân hàng (**Logistic Regression + WoE Scorecard**), mô hình cây tăng cường chủ lực (**LightGBM**) và mô hình học sâu chú ý tuần tự (**TabNet**).
4. **Tầng hiệu chỉnh xác suất và tối ưu ngưỡng quyết định trên tập `Validation`:** Chuyển đổi điểm số đầu ra của các mô hình về thang xác suất vỡ nợ thực nghiệm và xác định ngưỡng cắt tối thiểu hóa hàm chi phí sai lầm bất đối xứng mà không sử dụng bất kỳ thông tin nào từ tập `Test`.
5. **Tầng đánh giá cuối, giải thích mô hình và đóng gói giao diện trực quan:** Mở khóa tập `Test` để đo lường hiệu năng tổng quát hóa, phân tích ca lỗi, trích xuất giải thích toàn cục và cục bộ bằng **TreeSHAP**, kiểm toán chênh lệch giữa các phân nhóm khách hàng và kết xuất sang bảng điều khiển **RiskLab**.

### 3.1.2. Tổ chức mã nguồn theo chuỗi Artifact và cơ chế bảo vệ tập Test

Tuân thủ quy ước kỹ thuật của dự án, toàn bộ thực nghiệm được triển khai dưới dạng chuỗi notebook tuần tự không phụ thuộc vòng tròn. Mỗi giai đoạn ghi kết quả trung gian ra đĩa dưới định dạng nhị phân `.joblib` (hoặc `.zip` đối với trọng số mạng TabNet) đi kèm một hồ sơ siêu dữ liệu định dạng JSON (`*_registry.json` và `*_metadata.json`). Hồ sơ siêu dữ liệu này lưu giữ đầy đủ danh sách cột đặc trưng đầu vào, ánh xạ tên cột, cấu hình siêu tham số được chọn, hạt giống ngẫu nhiên `seed = 42`, phương pháp hiệu chỉnh, giá trị ngưỡng cắt tối ưu trên `Validation` và phiên bản thư viện thực thi.

Đặc biệt, để ngăn chặn sai lầm phổ biến trong thực nghiệm Học máy là chạy đi chạy lại đánh giá trên tập `Test` trong lúc tinh chỉnh code, nhánh phát triển Scorecard (`03a`) thiết lập hai chốt khóa phần mềm là `EVALUATE_TEST = False` và `ALLOW_FINAL_OVERWRITE = False`: mọi lần chạy thử nghiệm hoặc kiểm tra quy trình đều chỉ xuất kết quả vào nhánh `development_*` trên tập `Train` và `Validation`, không đọc nhãn `Test` để so sánh cấu hình và không ghi đè lên các tệp kết quả đánh giá cuối đã khóa.

---

## 3.2. Thiết kế mô hình cơ sở (Baseline) và các mô hình chính

Bảng 3.1 tóm tắt vai trò, dạng dữ liệu đầu vào, cơ chế xử lý mất cân bằng lớp và phương thức hiệu chỉnh xác suất của các nhánh mô hình được xây dựng trong đề tài.

**Bảng 3.1.** Đối chiếu thiết kế kỹ thuật giữa mô hình cơ sở và các mô hình thực nghiệm chính

| Thành phần thiết kế | Nhánh Baseline: Logistic + WoE Scorecard (`03a`) | Nhánh mô hình chính: LightGBM (`03b`) | Nhánh đối sánh nâng cao: LightGBM & TabNet (`05`) |
|---|---|---|---|
| **Vai trò trong đề tài** | Chuẩn tham chiếu tuyến tính, lập bảng điểm dễ giải trình | Mô hình dự báo chủ lực trên toàn bộ không gian đặc trưng | Đối sánh GBDT với Deep Tabular, trích xuất XAI & Fairness |
| **Biểu diễn đầu vào** | `raw.csv` ($10$ cột) / `features.csv.gz` ($159$ cột) $\to$ mã hóa `FoldSafeWOE` | `numeric.csv` ($19$ cột) / `numeric.csv.gz` ($356$ cột) | `numeric.csv` ($19$ cột) / `numeric.csv.gz` ($356$ cột; TabNet lọc $\le 64$ cột + `StandardScaler`) |
| **Xử lý mất cân bằng trên `Train`** | Đối sánh `none` và `class_weight = 'balanced'` trong CV | Trọng số mẫu `sample_weight.csv` trên tập `Train` | Huấn luyện trên phân bố gốc kết hợp hiệu chỉnh & dịch ngưỡng chi phí |
| **Cơ chế hiệu chỉnh PD** | Chọn tự động giữa `none`, `sigmoid` (Platt) và `isotonic` trên `Validation` | Hiệu chỉnh giải tích `prior_log_odds_shift` $\Delta = \ln(\omega_1 / \omega_0)$ | Hồi quy `Platt Scaling` trên phân vùng hiệu chỉnh riêng của `Validation` |
| **Công cụ giải thích** | Điểm thành phần từng giỏ (`Bin Points`) & Top $3$ `Reason Codes` | Độ quan trọng đặc trưng theo tổng độ lợi tách nút (`% Gain`) | Giá trị `TreeSHAP` toàn cục & Top $3$ đóng góp log-odds từng hồ sơ |

### 3.2.1. Thiết kế mô hình cơ sở (Baseline): Logistic Regression + WoE Credit Scorecard

Mô hình cơ sở được xây dựng trong notebook `03a_Logistic_WoE_Credit_Scorecard.ipynb` theo chuẩn phát triển bảng điểm tín dụng hai giai đoạn: biến đổi đặc trưng bằng bộ mã hóa **Fold-safe WoE Encoder** và khớp mô hình **Hồi quy Logistic nhất quán dấu**.

#### a) Bộ mã hóa Fold-safe WoE có ràng buộc gộp giỏ đơn điệu

Để đảm bảo không một phép tính phân vị, phân giỏ hay ước lượng tỷ lệ Tốt/Xấu nào nhìn trước dữ liệu ngoài phần huấn luyện hiện hành, lớp `FoldSafeWOE` tự đóng gói trọn vẹn bốn bước biến đổi bên trong phương thức `fit(X, y)`:
1. **Làm sạch và chặn ngưỡng ngoại lai cục bộ:** Thực hiện các phép chuẩn hóa miền xác định (tách mã `96/98`, lập tổng lần trễ hạn và tỷ số nợ trên *Give Me Some Credit*), sau đó ước lượng cặp phân vị $[1\%, 99\%]$ chỉ trên các biến số liên tục (có trên $10$ giá trị phân biệt) của tập đang khớp để chặn hai đầu ngoại lai. Với các biến phân loại trên *Home Credit*, những hạng mục có tần suất thấp hơn $\max(25, \, 0{,}005 \times N_{\text{fit}})$ được gom vào nhóm dự phòng `Other`.
2. **Phân giỏ khởi tạo và gộp giỏ lặp đảm bảo tính đơn điệu (*Monotonic Bin Merging*):** Mỗi biến số liên tục ban đầu được chia tối đa `n_bins = 10` giỏ theo phân vị. Thuật toán `_merge_numeric_cuts` kiểm tra lặp hai điều kiện chất lượng trên các giỏ không khuyết: (i) mỗi giỏ phải chứa tối thiểu $\max(50, \, \lceil 0{,}02 \times N_{\text{fit}} \rceil)$ hồ sơ và có ít nhất `min_good_bad = 20` quan sát ở mỗi lớp Tốt và Xấu; (ii) vector giá trị $\text{WoE}_k$ (với làm trơn Laplace `smoothing = 0.5`) phải biến thiên **đơn điệu không tăng hoặc không giảm** dọc theo thứ tự giá trị của biến (`enforce_monotonic = True`). Nếu còn giỏ yếu, thuật toán xóa ranh giới ngăn cách giữa giỏ yếu nhỏ nhất với giỏ lân cận nào có khoảng cách $|\Delta \text{WoE}|$ gần hơn; nếu mọi giỏ đã đủ mẫu nhưng dãy WoE chưa đơn điệu, thuật toán gộp cặp giỏ kề nhau có $|\Delta \text{WoE}|$ nhỏ nhất cho tới khi đạt tính đơn điệu hoàn toàn. Các giá trị khuyết `NaN` được gán vào một giỏ riêng để giữ nguyên tín hiệu khuyết thiếu.
3. **Sàng lọc đặc trưng theo IV và khử tương quan cặp:** Sau khi tính chỉ số $\text{IV}$ cho từng biến trên tập đang khớp, bộ mã hóa loại các biến có $\text{IV} < \text{iv\_threshold}$, sắp xếp các biến đạt ngưỡng theo thứ tự $\text{IV}$ giảm dần và duyệt chọn tham lam tối đa `max_features` biến ($10$ biến cho *Give Me Some Credit*, $30$ biến cho *Home Credit*): một biến ứng viên sẽ bị loại nếu có hệ số tương quan Pearson tuyệt đối trên không gian WoE vượt ngưỡng `max_abs_corr = 0.80` với bất kỳ biến mạnh hơn nào đã được chọn trước đó.

#### b) Hồi quy Logistic nhất quán dấu và quy đổi bảng điểm

Ngay cả khi đã lọc tương quan cặp $|r_{\text{WoE}}| < 0{,}80$, tổ hợp nhiều biến vẫn có thể phát sinh đa cộng tuyến làm đảo dấu một số hệ số hồi quy sang dương ($w_j \ge 0$), gây hiện tượng cộng điểm ngược chiều rủi ro. Hàm `fit_sign_consistent_logit` giải quyết triệt để vấn đề này bằng quy trình lọc lặp: khớp `LogisticRegression` (`solver = 'liblinear'`, `max_iter = 2000`, `random_state = 42`), kiểm tra toàn bộ vector hệ số $\mathbf{w}$, loại bỏ các biến vi phạm điều kiện $w_j < -10^{-8}$ (ghi nhận vào danh sách `sign_removed_features`) và khớp lại trên tập biến còn lại cho đến khi $100\%$ đặc trưng trong mô hình đều mang hệ số âm nghiêm ngặt.

Từ mô hình đã hội tụ và bảng kiểm tra nhân tử phóng đại phương sai $\text{VIF}$, hàm `make_scorecard` áp dụng đúng Công thức (1.8)–(1.9) với bộ thông số thang điểm chuẩn:
- Điểm tham chiếu `BASE_SCORE` ($P_0$) $= 600$ điểm tại tỷ lệ Tốt/Xấu `BASE_ODDS` ($\theta_0$) $= 50 : 1$.
- Bước nhân đôi tỷ số chênh `PDO` $= 20$ điểm (tương ứng $\text{Factor} = \frac{20}{\ln 2} \approx 28{,}8539$ và $\text{Offset} = 600 - \text{Factor} \cdot \ln 50 \approx 487{,}1229$).

Bên cạnh điểm số tổng hợp cho mỗi hồ sơ, hàm `make_reason_codes` tính mức hụt điểm (*point shortfall*) của khách hàng trên từng đặc trưng thứ $j$ so với giỏ có điểm tối đa của chính đặc trưng đó ($\Delta \text{Points}_{ij} = \max_k \text{Points}_{j,k} - \text{Points}_{i,j}$), từ đó trích xuất tự động **ba lý do hàng đầu (`reason_1`, `reason_2`, `reason_3`)** giải thích vì sao hồ sơ bị trừ điểm tín dụng nhiều nhất.

### 3.2.2. Thiết kế mô hình chính: LightGBM trên dữ liệu bảng giàu đặc trưng

Mô hình dự báo chủ lực của đề tài được triển khai tại notebook `03b-light-gbm.ipynb` trên hệ biểu diễn `numeric.csv` ($19$ đặc trưng cho *Give Me Some Credit*) và `numeric.csv.gz` ($356$ đặc trưng cho *Home Credit Default Risk*).

Để tận dụng tối đa khả năng xử lý dữ liệu bảng lớn và mất cân bằng lớp của LightGBM trong khi vẫn giữ xác suất đầu ra bám sát tỷ lệ vỡ nợ thực tế, kiến trúc huấn luyện được thiết kế với ba điểm nhấn kỹ thuật:
1. **Chuẩn hóa ký tự tên cột có ánh xạ hai chiều:** Do các cột mã hóa one-hot từ `HomeCreditPreprocessor` chứa các ký tự đặc biệt (`<`, `>`, khoảng trắng, dấu phân cách) có thể xung đột với bộ phân tích cú pháp JSON nội bộ của C++ LightGBM Booster, hàm `sanitize_feature_names` chuyển đổi toàn bộ tên cột sang chuỗi ký tự an toàn đồng nhất trên cả bốn tập dữ liệu, đồng thời lưu bảng ánh xạ hai chiều `feature_mapping` vào `*_registry.json` để khôi phục tên gốc chính xác khi xuất bảng độ quan trọng đặc trưng và báo cáo.
2. **Tách biệt trọng số giữa huấn luyện và kiểm định:** Tập `Train` được đóng gói vào cấu trúc `lgb.Dataset` cùng vector trọng số cân bằng lớp `sample_weight.csv` học từ tập `Train` ($\omega_1 / \omega_0 \approx 13{,}96$ trên GMSC và $\omega_1 / \omega_0 \approx 11{,}39$ trên Home Credit) nhằm buộc gradient bậc nhất và bậc hai ở Công thức (1.13) chú trọng tương xứng tới nhóm hồ sơ vỡ nợ. Ngược lại, tập `Validation` hoàn toàn **không gán trọng số mẫu** để chỉ số theo dõi dừng sớm (`average_precision`) và hàm chi phí phản ánh trung thực phân bố quần thể gốc. Mọi lượt chạy đều bật chế độ tất định `deterministic = True`, `force_col_wise = True`, `seed = 42` và tắt lọc trước đặc trưng `feature_pre_filter = False` (nhằm đảm bảo tính tương thích hoàn toàn khi dùng chung bộ đệm `lgb.Dataset` giữa các cấu hình có ngưỡng `min_child_samples` khác nhau).
3. **Khôi phục xác suất thực bằng dịch chuyển log-odds tiên nghiệm:** Thay vì dùng trực tiếp xác suất Sigmoid trên biên cây đã bị phình đại do trọng số mẫu, hàm suy luận `predict_proba` trích xuất biên điểm thô `raw_score = True` tại đúng vòng lặp tối ưu `best_iteration`, rồi trừ đi hằng số dịch chuyển tiên nghiệm giải tích $\Delta = \ln(\omega_1 / \omega_0)$ theo Công thức (1.22) (với giá trị thực tế $\Delta = 2{,}6364$ trên *Give Me Some Credit* và $\Delta = 2{,}4325$ trên *Home Credit Default Risk*) trước khi đưa qua hàm `expit` ($\sigma$).

Song song với nhánh LightGBM tối ưu chuyên sâu ở `03b`, trong thực nghiệm mở rộng tại notebook `05_Advanced_XAI_Calibration_Fairness.ipynb`, một mô hình `LGBMClassifier` tiêu chuẩn không trọng số lớp (`n_estimators = 250`, `learning_rate = 0.05`, `num_leaves = 31`, `n_jobs = 4`, `random_state = 42`) cũng được huấn luyện trên cùng tập `numeric` và đi qua cùng một bộ hậu hiệu chỉnh Platt Scaling với TabNet, đóng vai trò điểm neo đối sánh trực tiếp và nguồn trích xuất giá trị giải thích **TreeSHAP**.

### 3.2.3. Thiết kế mô hình học sâu đối sánh: TabNet

Nhằm khảo sát thực nghiệm xem kiến trúc mạng nơ-ron chú ý tuần tự hiện đại hoạt động ra sao khi đặt cạnh GBDT trên bài toán rủi ro tín dụng, mô hình **TabNet** (`pytorch-tabnet`) được thiết kế trong notebook `05_Advanced_XAI_Calibration_Fairness.ipynb` với quy trình tiền xử lý và kiểm soát tài nguyên chặt chẽ:
1. **Lựa chọn không gian con đặc trưng và lấy mẫu phân tầng có kiểm soát:** Do mạng chú ý nối tiếp trên hàng trăm chiều one-hot và hàng trăm nghìn mẫu tiêu tốn bộ nhớ/thời gian CPU rất lớn, pipeline xếp hạng đặc trưng theo độ quan trọng học được trên tập `Train` để giữ lại tối đa `TABNET_MAX_FEATURES = 64` đặc trưng giàu tín hiệu nhất (giữ trọn vẹn $19$ đặc trưng trên *Give Me Some Credit* và chọn top $64$ trên $356$ đặc trưng của *Home Credit*). Tiếp đó, hàm `stratified_subset` trích xuất phân tầng tối đa `TABNET_TRAIN_LIMIT = 20.000` hồ sơ từ tập `Train` làm tập huấn luyện và tối đa `TABNET_VALID_LIMIT = 4.000` hồ sơ từ phân vùng dừng sớm của tập `Validation` với `random_state = 42`, bảo toàn chính xác tỷ lệ lớp dương gốc.
2. **Chuẩn hóa Z-score chống rò rỉ và cấu hình kiến trúc mạng:** Khác với cây quyết định bất biến theo phép biến đổi đơn điệu từng trục, các tầng tuyến tính và GLU của TabNet nhạy cảm mạnh với sự chênh lệch bậc độ lớn giữa các biến (chẳng hạn thu nhập hàng trăm nghìn so với biến cờ nhị phân $0/1$). Vì vậy, một bộ `StandardScaler` được khớp (`fit`) **chỉ trên tập con huấn luyện của TabNet**, lưu ra tệp `*_tabnet_scaler.joblib`, rồi dùng để chuẩn hóa nhất quán cho tập dừng sớm, tập `Validation` và tập `Test` dưới dạng `float32`. Kiến trúc `TabNetClassifier` được cấu hình gọn để hạn chế quá khớp: chiều vector quyết định và vector chú ý `n_d = 8`, `n_a = 8`, số bước suy luận tuần tự `n_steps = 3`, hệ số thư giãn mặt nạ chú ý `gamma = 1.3`, huấn luyện bằng cỡ lô `batch_size = 1024` kèm chuẩn hóa lô ảo (*Ghost Batch Normalization*) `virtual_batch_size = 128`, tối đa `max_epochs = 20` và dừng sớm với `patience = 5` theo chỉ số `AUC`.

---

## 3.3. Chiến lược tối ưu siêu tham số, chống quá khớp và triển khai Demo

### 3.3.1. Chiến lược tối ưu siêu tham số và các cơ chế chống quá khớp

Dữ liệu tín dụng nhiễu và mất cân bằng rất dễ xảy ra hiện tượng mô hình ghi nhớ các cụm ngoại lai trên tập `Train` nhưng suy giảm khả năng xếp hạng trên dữ liệu mới. Đề tài kết hợp đồng bộ các kỹ thuật điều chuẩn cấu trúc và lựa chọn mô hình thận trọng cho từng họ thuật toán:

#### a) Lưới tìm kiếm kiểm định chéo và quy tắc Một sai số chuẩn (One-Standard-Error Rule) cho Scorecard (`03a`)

Ở chế độ chạy đầy đủ (`RUN_MODE = 'full'`), tập `Train` được chia thành $5$ fold phân tầng (`StratifiedKFold`, `shuffle = True`, `random_state = 42`). Trên từng fold, hệ thống duyệt toàn diện tích Đề-các của bốn chiều siêu tham số:
- Ngưỡng lọc giá trị thông tin $\text{iv\_threshold} \in \{0{,}01; \, 0{,}02; \, 0{,}03; \, 0{,}05; \, 0{,}08; \, 0{,}10\}$ ($6$ mức).
- Nghịch đảo hệ số điều chuẩn $C \in \{0{,}01; \, 0{,}03; \, 0{,}1; \, 0{,}3; \, 1; \, 3; \, 10; \, 30\}$ ($8$ mức).
- Dạng hàm phạt điều chuẩn $\text{penalty} \in \{L_1, \, L_2\}$ ($2$ mức).
- Chế độ trọng số lớp $\text{class\_weight} \in \{\text{none}, \, \text{balanced}\}$ ($2$ mức).

Tổng cộng **$6 \times 8 \times 2 \times 2 = 192$ cấu hình** được đánh giá qua $5$ fold ($960$ mô hình khớp độc lập cho mỗi bộ dữ liệu; nhờ tối ưu hóa kỹ thuật chỉ khớp `FoldSafeWOE` một lần tại ngưỡng $\min(\text{IV}) = 0{,}01$ trên mỗi fold rồi trích tập con cột cho các ngưỡng IV cao hơn, toàn bộ quá trình vẫn đảm bảo không rò rỉ mà giảm được $6$ lần chi phí phân giỏ lặp).

Thay vì chọn máy móc cấu hình đạt trung bình $\overline{\text{ROC-AUC}}$ cao nhất tuyệt đối (thường kéo theo ngưỡng IV thấp, nhiều biến yếu và $C$ lớn dễ kém bền vững), thuật toán chọn mô hình áp dụng **quy tắc Một sai số chuẩn (*One-Standard-Error Rule*)**: gọi $(\overline{\text{AUC}}_{\max}, s_{\max})$ là trung bình và độ lệch chuẩn qua $5$ fold của cấu hình đứng đầu, mọi cấu hình nằm trong biên sai số chuẩn thống kê:

$$\overline{\text{AUC}} \ge \overline{\text{AUC}}_{\max} - \frac{s_{\max}}{\sqrt{5}} \tag{3.1}$$

đều được coi là tương đương về năng lực phân tách. Trong nhóm cấu hình đạt chuẩn này, hệ thống sắp xếp ưu tiên chọn mô hình **tối giản và điều chuẩn chặt nhất** theo thứ tự: (1) số lượng đặc trưng trung bình ít nhất $\to$ (2) tham số $C$ nhỏ nhất (cường độ phạt mạnh nhất) $\to$ (3) ưu tiên điều chuẩn thưa $L_1$ $\to$ (4) phương sai giữa các fold nhỏ nhất $\to$ (5) trung bình `PR-AUC` cao nhất. Áp dụng quy tắc này trên tập `Train` đã chốt được cấu hình rất gọn và ổn định cho cả hai bộ dữ liệu: trên *Give Me Some Credit* chọn `iv_threshold = 0.08, C = 0.01, penalty = 'l1', class_weight = 'balanced'` (giữ $6$ đặc trưng cốt lõi); trên *Home Credit Default Risk* chọn `iv_threshold = 0.03, C = 0.01, penalty = 'l1', class_weight = 'balanced'` (giữ $18$ đặc trưng sau bước lọc nhất quán dấu).

#### b) Đối sánh cấu trúc độ sâu – điều chuẩn và dừng sớm trên LightGBM (`03b`)

Với chiến lược phát triển cây theo lá (*Leaf-wise*) của LightGBM, cặp siêu tham số quyết định trực tiếp ranh giới giữa học tín hiệu phi tuyến và quá khớp là số lá tối đa mỗi cây (`num_leaves`), số quan sát tối thiểu tại một nút lá (`min_child_samples`) cùng bộ hệ số phạt $L_1, L_2$ và tỷ lệ lấy mẫu ngẫu nhiên đặc trưng. Ba cấu hình đại diện cho ba chế độ dung lượng mô hình được thiết kế đối sánh trên tập `Validation` (Bảng 3.2), tất cả đều giới hạn tối đa `num_boost_round = 1000` cây và kích hoạt **dừng sớm sau `100` vòng liên tiếp** (`early_stopping_rounds = 100`) không cải thiện `average_precision` trên tập `Validation`.

**Bảng 3.2.** Ba cấu hình siêu tham số kiểm soát dung lượng và điều chuẩn của mô hình LightGBM (`03b`)

| Tên cấu hình | `learning_rate` ($\eta$) | `num_leaves` ($J_{\max}$) | `min_child_samples` | `feature_fraction` | `bagging_fraction` (`freq=1`) | `lambda_l1` ($\lambda_1$) | `lambda_l2` ($\lambda_2$) | Định hướng thiết kế |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | $0{,}05$ | $31$ | $50$ | $0{,}80$ | $0{,}80$ | $0{,}1$ | $1{,}0$ | Cấu hình cân bằng tiêu chuẩn |
| `shallow_regularized` | $0{,}05$ | $15$ | $100$ | $0{,}70$ | $0{,}80$ | $0{,}5$ | $5{,}0$ | Cây nông, lá lớn, phạt $L_1/L_2$ mạnh chống nhiễu |
| `deeper_slow` | $0{,}03$ | $63$ | $30$ | $0{,}90$ | $0{,}80$ | $0{,}0$ | $2{,}0$ | Cây sâu nắm bắt tương tác bậc cao, bước học chậm |

Cấu hình tối ưu cho từng bộ dữ liệu được lựa chọn hoàn toàn dựa trên chỉ số **`PR-AUC` cao nhất trên tập `Validation`** (nếu bằng nhau xét tiếp `ROC-AUC`), và giữ nguyên đúng mô hình tại vòng `best_iteration` đã khớp trên `Train` (không gộp `Validation` vào huấn luyện lại nhằm giữ tập `Validation` hoàn toàn khách quan cho bước xác định ngưỡng cắt kế tiếp). Thực tế thực nghiệm trên cả hai bộ dữ liệu đều ghi nhận cấu hình điều chuẩn mạnh **`shallow_regularized`** giành chiến thắng (hội tụ tại vòng $356$ trên GMSC và vòng $816$ trên Home Credit), cho thấy việc giới hạn cây ở $15$ lá và yêu cầu tối thiểu $100$ hồ sơ mỗi lá phát huy hiệu quả chống quá khớp rất rõ rệt trên dữ liệu tín dụng nhiễu.

### 3.3.2. Giao thức tách vai trò tập Validation cho Hiệu chỉnh xác suất và Tối ưu ngưỡng chi phí

Một rủi ro tinh vi trong thiết kế pipeline Học máy là sử dụng đi sử dụng lại cùng một tập `Validation` vừa để dừng sớm mô hình, vừa khớp bộ hiệu chỉnh xác suất, vừa quét tìm ngưỡng quyết định — khiến bộ hiệu chỉnh và ngưỡng cắt bị thiên lệch theo nhiễu của chính các mẫu dùng để dừng sớm. Đề tài khắc phục điểm này bằng các giao thức tách vùng kiểm định chặt chẽ:

1. **Giao thức kiểm định chéo hiệu chỉnh trên nhánh Scorecard (`03a`):** Tập `Validation` được chia đôi phân tầng ($50\%$ khớp thử, $50\%$ kiểm tra độc lập) để so sánh ba ứng viên hiệu chỉnh xác suất (`none`, `sigmoid` — Platt Scaling, và `isotonic` — Isotonic Regression), xếp hạng theo tiêu chí `Brier Score` nhỏ nhất rồi đến `Log Loss` (kết quả chọn `isotonic` cho *Give Me Some Credit* và `sigmoid` cho *Home Credit*). Sau khi xác định được phương pháp phù hợp nhất, hệ thống chạy kiểm định chéo `5-Fold StratifiedKFold` ngay trên tập `Validation` để sinh vector xác suất dự đoán *out-of-fold calibrated*, từ đó mới quét tìm ngưỡng cắt tối ưu $\tau^*$ cực tiểu hóa hàm chi phí $5 \cdot \text{FN} + 1 \cdot \text{FP}$ (kèm bảng phân tích độ nhạy ở các tỷ lệ chi phí $2:1$, $5:1$ và $10:1$).
2. **Giao thức chia ba phân vùng độc lập trên nhánh Đối sánh nâng cao (`05`):** Để đặt LightGBM và TabNet lên cùng mặt bằng đánh giá hoàn toàn không chồng lấn vai trò, toàn bộ tập `Validation` được chia phân tầng thành **ba tập con rời nhau theo tỷ lệ $\frac{1}{3} : \frac{1}{3} : \frac{1}{3}$** (`SEED = 42`, kiểm tra `assert` giao rỗng tuyệt đối giữa ba tập chỉ số):
   - *Phân vùng 1 — Dừng sớm (`early_stop`: $10.000$ hồ sơ trên GMSC; $20.500$ hồ sơ trên Home Credit):* Chỉ dùng để theo dõi `AUC` dừng sớm quá trình huấn luyện TabNet.
   - *Phân vùng 2 — Hiệu chỉnh xác suất (`calibration`: $10.001$ hồ sơ trên GMSC; $20.501$ hồ sơ trên Home Credit):* Chỉ dùng để khớp mô hình hồi quy một biến **Platt Scaling** (`LogisticRegression(C=1e6)`) trên logit của xác suất dự báo thô cho từng mô hình.
   - *Phân vùng 3 — Tối ưu ngưỡng quyết định (`threshold`: $10.001$ hồ sơ trên GMSC; $20.501$ hồ sơ trên Home Credit):* Áp bộ hiệu chỉnh Platt vừa học ở Phân vùng 2 sang Phân vùng 3 và duyệt toàn bộ các điểm cắt ứng viên bằng thuật toán mảng cộng dồn tiền tố $\mathcal{O}(N \log N)$ (`choose_threshold`) để tìm ngưỡng $\tau^*$ cực tiểu hóa tổng chi phí $5 \cdot \text{FN}(\tau) + 1 \cdot \text{FP}(\tau)$. Sau bước này, cặp bộ hiệu chỉnh Platt và ngưỡng $\tau^*$ được đóng băng hoàn toàn để chuyển sang chấm điểm một lần trên tập `Test`.

### 3.3.3. Thiết kế và triển khai giao diện Demo tra cứu cục bộ (RiskLab Dashboard)

Để chuyển hóa các kết quả định lượng, đường cong hiệu chỉnh, kiểm toán công bằng và giá trị giải thích SHAP thành một công cụ trực quan dễ khai thác mà không phụ thuộc vào hạ tầng máy chủ đám mây hay kết nối mạng, nhóm xây dựng ứng dụng web tĩnh cục bộ **RiskLab — Bảng điều khiển rủi ro tín dụng** thông qua cặp thành phần `notebooks/07_Dashboard_Export.ipynb` và `dashboard/index.html`.

#### a) Kiến trúc đóng gói dữ liệu tĩnh không máy chủ (Serverless Local Bundle)

Khi mở trực tiếp một tệp HTML từ ổ đĩa cục bộ qua giao thức `file://`, các trình duyệt hiện đại chặn lệnh đọc tệp JSON/CSV bằng `fetch()` do chính sách bảo mật nguồn chéo (CORS). Notebook `07_Dashboard_Export.ipynb` giải quyết bài toán kỹ thuật này bằng cách đọc các tệp kết quả đã tính trên tập `Test` tại `reports/advanced/`, kiểm định tính duy nhất của mã hồ sơ cùng tính toàn vẹn không khuyết trên $14$ cột bắt buộc, tính sẵn tọa độ đường cong hiệu chỉnh $10$ giỏ phân vị (`calibration_curve`, `strategy = 'quantile'`) cho cả xác suất thô lẫn xác suất sau Platt, sau đó biên dịch đầu ra thành các mô-đun biến toàn cục JavaScript trong thư mục `dashboard/data/`:
- Tệp nhẹ `summary.js` (`window.RISK_SUMMARY`): nạp ngay khi khởi động trang, chứa bảng chỉ số đánh giá tổng hợp của các mô hình, dữ liệu đường cong độ tin cậy và toàn bộ bảng kiểm toán công bằng của từng bộ dữ liệu.
- Các tệp bản ghi chi tiết `give_me_some_credit.js` ($30.000$ hồ sơ test) và `home_credit_default_risk.js` ($61.503$ hồ sơ test) (`window.RISK_RECORDS`): lưu dưới dạng mảng nén vị trí đến $6$ chữ số thập phân và chỉ được gắn thẻ `<script>` nạp lười (*lazy-loading*) theo yêu cầu khi người dùng thực hiện tra cứu hồ sơ, kèm cơ chế mã phiên (`request token`) chống xung đột bất đồng bộ khi chuyển đổi nhanh giữa các bộ dữ liệu.

#### b) Bốn phân hệ phân tích trên giao diện RiskLab

Giao diện `dashboard/index.html` được xây dựng hoàn toàn bằng HTML5, CSS Grid đáp ứng đa kích thước màn hình và JavaScript thuần kết hợp đồ họa vector SVG nội tuyến (không phụ thuộc bất kỳ thư viện CDN bên ngoài nào), cung cấp bốn không gian phân tích liên hoàn:
1. **Không gian Tổng quan & Đối sánh mô hình (`#tong-quan`):** Cho phép chuyển đổi linh hoạt giữa các bộ dữ liệu, hiển thị bốn thẻ chỉ số chủ đạo trên tập `Test` (`ROC-AUC`, `Recall` tại ngưỡng tối ưu chi phí, `Brier Score` và tổng số hồ sơ/số ca rủi ro thực tế trong tập `Test`) cùng bảng đối sánh trực tiếp hiệu năng sau hiệu chỉnh Platt giữa mô hình chính **LightGBM** và mô hình thử nghiệm **TabNet**.
2. **Không gian Độ tin cậy xác suất (`#hieu-chinh`):** Vẽ đồ thị SVG đường cong độ tin cậy (*Reliability Curve*) $10$ phân vị trên tập `Test`, đặt chồng đường xác suất trước hiệu chỉnh và đường xác suất sau hiệu chỉnh Platt lên đường chéo chuẩn $45^\circ$ (kèm chú thích tương tác từng điểm phân vị) để người xem kiểm chứng trực quan hiệu quả hiệu chỉnh xác suất vỡ nợ.
3. **Không gian Kiểm toán công bằng (`#cong-bang`):** Cung cấp bộ lọc kép theo thuộc tính phân nhóm (`Nhóm tuổi`, `Giới tính`, `Xếp hạng vùng`) và theo thước đo (`Tỷ lệ phê duyệt`, `TPR phát hiện vỡ nợ`, `FPR từ chối nhầm`, `Brier Score`), đồng thời tự động tính biên độ chênh lệch lớn nhất ($\max - \min$) giữa các nhóm đủ quy mô thống kê ($\ge 30$ hồ sơ) và gắn dấu cảnh báo `*` cho các nhóm mẫu nhỏ.
4. **Không gian Tra cứu và Giải thích từng hồ sơ cá thể (`#ho-so`):** Hỗ trợ nhập mã định danh hồ sơ (`row_id` hoặc `SK_ID_CURR`) hoặc chọn ngẫu nhiên một hồ sơ từ tập `Test` để xem thẻ kết quả thẩm định mô phỏng: xác suất vỡ nợ trước và sau Platt, ngưỡng cắt chi phí đang áp dụng, nhãn quyết định mô phỏng (`Phê duyệt` / `Từ chối`), nhãn thực tế đối chiếu và biểu đồ thanh ngang biểu diễn chiều tác động (`Tăng rủi ro` màu đỏ / `Giảm rủi ro` màu xanh) cùng giá trị đóng góp log-odds của **Top $3$ đặc trưng SHAP** lớn nhất, kèm nút kết xuất nhanh kết quả tra cứu của hồ sơ ra tệp `.csv`. Giao diện cũng tích hợp rõ thông điệp giới hạn học thuật: công cụ chỉ tra cứu kết quả đánh giá trên các hồ sơ tập `Test` đã khóa nhằm minh họa khả năng giải thích mô hình, không nhận nhập liệu chấm điểm cho khách hàng mới ngoài thực tế.

<div style="page-break-after: always;"></div>

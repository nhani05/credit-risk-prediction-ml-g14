# CHƯƠNG 4: THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ

Chương này trình bày môi trường thực thi, kịch bản đánh giá và toàn bộ kết quả thực nghiệm định lượng của các mô hình trên hai bộ dữ liệu *Give Me Some Credit* và *Home Credit Default Risk*. Tiếp nối phần đối sánh hiệu năng xếp hạng và hiệu chỉnh xác suất, chương đi sâu vào phân tích ma trận nhầm lẫn dưới tác động của ngưỡng cắt chi phí, mổ xẻ các hồ sơ dự đoán sai điển hình trên tập kiểm thử, đối chiếu giải thích mô hình thông qua độ quan trọng đặc trưng cùng giá trị **TreeSHAP**, và phân tích kết quả kiểm toán độ chênh lệch giữa các phân nhóm khách hàng. Toàn bộ số liệu trong chương được trích xuất nguyên bản từ các tệp kết quả tại `models/scorecard/`, `models/lightgbm/`, `models/advanced/`, `reports/lightgbm/` và `reports/advanced/`.

---

## 4.1. Môi trường thực nghiệm

### 4.1.1. Cấu hình phần cứng và hệ điều hành

Các thực nghiệm tiền xử lý, kiểm định chéo, huấn luyện mô hình, tính toán giá trị SHAP và xuất dữ liệu Dashboard được thực hiện thống nhất trên máy trạm cục bộ chạy hệ điều hành Linux nhằm đảm bảo tính tất định số học:
- **Hệ điều hành:** Linux x86_64 (`Kernel 7.0.0-48-generic`, `glibc 2.43`).
- **Bộ vi xử lý (CPU):** `Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz` ($4$ nhân vật lý / $8$ luồng xử lý logic).
- **Bộ nhớ trong (RAM):** $15.679.388\text{ kB}$ ($\approx 15{,}68\text{ GB}$ khả dụng trên thanh $16\text{ GB}$).
- **Chế độ thiết bị tính toán:** Toàn bộ các thuật toán Hồi quy Logistic WoE (`03a`), LightGBM (`03b` sử dụng đa luồng `n_jobs = -1`; `05` giới hạn `n_jobs = 4`) và mạng học sâu TabNet (`05` cấu hình `device_name = 'cpu'`, `torch.set_num_threads(4)`) đều được chạy trên CPU để duy trì khả năng tái lập đồng nhất trên máy cá nhân của mọi thành viên trong nhóm.

### 4.1.2. Phần mềm, thư viện và thiết lập tái lập

Môi trường phần mềm được cô lập trong môi trường ảo Python (`.venv`) với phiên bản chi tiết của các thư viện khoa học dữ liệu và Học máy liệt kê tại Bảng 4.1 (riêng nhánh phát triển Scorecard `03a` được một thành viên nhóm thực thi độc lập trên môi trường tương thích `Python 3.14.3`, `pandas 3.1.2`, `scikit-learn 1.9.1` ghi nhận trực tiếp trong `models/scorecard/*_registry.json`, đối chiếu khớp hoàn toàn mã băm và số dòng các tập dữ liệu đã chia).

**Bảng 4.1.** Phiên bản ngôn ngữ và các thư viện cốt lõi trong môi trường thực nghiệm

| Nhóm chức năng | Thư viện / Công cụ | Phiên bản thực tế | Vai trò trong quy trình thực nghiệm |
|---|---|---|---|
| **Ngôn ngữ & Quản lý gói** | `Python` | `3.14.4` (`3.14.3` ở `03a`) | Môi trường thực thi toàn bộ chuỗi Jupyter Notebook |
| **Xử lý mảng & Bảng dữ liệu** | `numpy` / `pandas` / `scipy` | `2.5.5` / `3.1.2` / `1.18.1` | Tính toán ma trận, tổng hợp đa bảng theo khối, biến đổi `logit`/`expit` |
| **Học máy cổ điển & Hiệu chỉnh** | `scikit-learn` | `1.10.0` (`1.9.1` ở `03a`) | Chia tập phân tầng, Hồi quy Logistic, Platt Scaling, Isotonic, bộ độ đo |
| **Cây quyết định tăng cường** | `lightgbm` | `4.7.0` | Huấn luyện mô hình GBDT chủ lực và trích xuất đóng góp cây |
| **Học sâu dữ liệu bảng** | `pytorch-tabnet` / `torch` | `4.1.0` / `2.16.0+cu132` | Xây dựng và huấn luyện kiến trúc chú ý tuần tự TabNet |
| **Giải thích mô hình (XAI)** | `shap` | `0.54.1` | Phân rã giá trị Shapley (`TreeExplainer`) và vẽ biểu đồ tổng hợp |
| **Trực quan hóa & Lưu trữ** | `matplotlib` / `seaborn` / `joblib` | `3.11.2` / `0.13.2` / `1.6.0` | Xuất hệ thống biểu đồ `.png` (`150 DPI`) và đóng gói mô hình `.joblib` |

Để đảm bảo tính tái lập tuyệt đối (*Reproducibility*), hạt giống ngẫu nhiên cố định **`SEED = 42`** được truyền xuyên suốt mọi hàm có yếu tố ngẫu nhiên: chia tập `Train / Validation / Test`, tạo fold kiểm định chéo, lấy mẫu con phân tầng cho TabNet, lấy mẫu hàng/cột và chế độ tất định `deterministic = True` của LightGBM, khởi tạo trọng số `torch.manual_seed(42)` và chọn mẫu vẽ biểu đồ SHAP.

---

## 4.2. Kịch bản thực nghiệm và bảng so sánh định lượng giữa các mô hình

### 4.2.1. Thiết kế kịch bản thực nghiệm và kết quả tinh chỉnh cấu hình

Thực nghiệm được tổ chức thành ba kịch bản nối tiếp nhau trên từng bộ dữ liệu độc lập:
1. **Kịch bản 1 — Tuyển chọn và thẩm định mô hình cơ sở Logistic Regression + WoE Scorecard trên tập phát triển (`03a`):** Thực hiện kiểm định chéo `5-Fold` trên tập `Train` ($192$ cấu hình), chọn mô hình tối giản theo quy tắc *One-Standard-Error*, khớp lại trên toàn tập `Train`, sau đó lựa chọn phương pháp hiệu chỉnh xác suất và ngưỡng chi phí bằng giao thức *out-of-fold* trên tập `Validation`. Tuân thủ đúng chốt khóa bảo vệ `EVALUATE_TEST = False` đang kích hoạt trong `models/scorecard/*_registry.json` (`status = "selected_on_validation"`, `test_evaluated = false`), báo cáo chỉ trình bày số liệu kiểm định chéo và `Validation` đã xác thực của nhánh Scorecard, không suy diễn hay gán số liệu tập `Test` chưa mở khóa.
2. **Kịch bản 2 — Tinh chỉnh cấu trúc cây và đánh giá khóa cuối mô hình chính LightGBM có trọng số lớp (`03b`):** So sánh ba cấu hình dung lượng cây (`baseline`, `shallow_regularized`, `deeper_slow`) trên tập `Validation` với dừng sớm $100$ vòng theo `PR-AUC`, khử độ lệch tiên nghiệm $\Delta = \ln(\omega_1 / \omega_0)$, chốt cấu hình tối ưu cùng ngưỡng chi phí $\tau^*$ trên `Validation` rồi mở khóa đánh giá một lần trên tập `Test` (so sánh trực tiếp ngưỡng mặc định $\tau = 0{,}50$ và ngưỡng tối ưu chi phí $\tau^*$).
3. **Kịch bản 3 — Đối sánh trực tiếp GBDT (LightGBM) và Deep Tabular (TabNet) trên cùng mặt bằng hậu hiệu chỉnh Platt (`05`):** Sử dụng giao thức tách $3$ phân vùng rời nhau của tập `Validation` (`early_stop`, `calibration`, `threshold`) để đánh giá song song hai họ mô hình trước và sau hiệu chỉnh Platt trên tập `Test`.

Kết quả tinh chỉnh siêu tham số của hai giai đoạn phát triển được ghi nhận cụ thể như sau:
- **Ở nhánh Baseline Scorecard (`03a`):** Trên *Give Me Some Credit*, quy tắc *One-Standard-Error* chọn cấu hình `iv_threshold = 0.08, C = 0.01, penalty = 'l1', class_weight = 'balanced'` đạt `5-Fold CV ROC-AUC` $= 0{,}8575 \pm 0{,}0047$ (`CV PR-AUC` $= 0{,}3806$), giữ lại đúng **$6$ đặc trưng** có hệ số âm nhất quán (`late_count_total`, `credit_utilization`, `NumberOfTimes90DaysLate`, `NumberOfTime60-89DaysPastDueNotWorse`, `age`, `dti_proxy`; không có biến nào vi phạm dấu) với điểm cơ sở `base_points` $= 486{,}99$ điểm, chọn bộ hiệu chỉnh **`isotonic`** và ngưỡng cắt $\tau^* = 0{,}1720$. Trên *Home Credit Default Risk*, quy tắc chọn cấu hình `iv_threshold = 0.03, C = 0.01, penalty = 'l1', class_weight = 'balanced'` đạt `5-Fold CV ROC-AUC` $= 0{,}7510 \pm 0{,}0038$ (`CV PR-AUC` $= 0{,}2269$); vòng lặp kiểm định dấu đã tự động loại $7$ biến đảo dấu do cộng tuyến (`age_years`, `bureau_AMT_CREDIT_SUM_DEBT`, `AMT_GOODS_PRICE`, `FLAG_EMP_PHONE`, `REG_CITY_NOT_WORK_CITY`, `NAME_INCOME_TYPE`, `installments_days_late_max`), chốt lại **$18$ đặc trưng** ổn định với `base_points` $= 487{,}21$ điểm, bộ hiệu chỉnh **`sigmoid`** và ngưỡng cắt $\tau^* = 0{,}1550$.
- **Ở nhánh mô hình chính LightGBM (`03b`):** Bảng 4.2 và Hình 4.1 trình bày kết quả đối sánh ba cấu hình siêu tham số trên tập `Validation`. Trên cả hai bộ dữ liệu, cấu hình cây nông điều chuẩn mạnh **`shallow_regularized`** (`num_leaves = 15`, `min_child_samples = 100`, `lambda_l1 = 0.5`, `lambda_l2 = 5.0`) đều vượt lên dẫn đầu đồng thời về `PR-AUC`, `ROC-AUC` và `Log Loss` nhỏ nhất (hội tụ sau $356$ cây trong $2{,}20$ giây trên GMSC và sau $816$ cây trong $572{,}25$ giây trên Home Credit). Ngược lại, cấu hình cây sâu `deeper_slow` (`num_leaves = 63`, `min_child_samples = 30`) tốn thời gian huấn luyện gấp gần hai lần trên Home Credit ($1.073{,}89$ giây) nhưng lại cho `PR-AUC` thấp hơn và `Log Loss` cao hơn do bắt đầu khớp vào nhiễu cục bộ.

**Bảng 4.2.** Kết quả đối sánh ba cấu hình siêu tham số LightGBM trên tập `Validation` (từ `reports/lightgbm/tuning.csv`)

| Bộ dữ liệu | Cấu hình ứng viên | Vòng dừng tối ưu (`best_iteration`) | `Val ROC-AUC` | `Val PR-AUC` | `Val Gini` | `Val KS` | `Val Log Loss` | Thời gian chạy (giây) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Give Me Some Credit* | **`shallow_regularized` (Chọn)** | **$356$** | **$0{,}8630$** | **$0{,}3885$** | **$0{,}7260$** | $0{,}5678$ | **$0{,}1789$** | **$2{,}20$** |
| | `baseline` | $179$ | $0{,}8623$ | $0{,}3882$ | $0{,}7247$ | $0{,}5676$ | $0{,}1793$ | $3{,}46$ |
| | `deeper_slow` | $263$ | $0{,}8605$ | $0{,}3872$ | $0{,}7211$ | **$0{,}5681$** | $0{,}1804$ | $3{,}95$ |
| *Home Credit Default Risk* | **`shallow_regularized` (Chọn)** | **$816$** | **$0{,}7727$** | **$0{,}2581$** | **$0{,}5454$** | **$0{,}4091$** | **$0{,}2425$** | $572{,}25$ |
| | `baseline` | $278$ | $0{,}7717$ | $0{,}2575$ | $0{,}5433$ | $0{,}4074$ | $0{,}2427$ | **$315{,}74$** |
| | `deeper_slow` | $528$ | $0{,}7720$ | $0{,}2562$ | $0{,}5441$ | $0{,}4090$ | $0{,}2443$ | $1.073{,}89$ |

![So sánh hiệu năng trên tập Validation giữa ba cấu hình siêu tham số của LightGBM](../reports/lightgbm/figures/lightgbm_tuning_comparison.png)

*Hình 4.1. So sánh PR-AUC, ROC-AUC và Log Loss trên tập Validation của ba cấu hình siêu tham số LightGBM trên hai bộ dữ liệu (trích xuất từ `reports/lightgbm/figures/lightgbm_tuning_comparison.png`).*

Để có mặt bằng đối chiếu trực tiếp và công bằng hoàn toàn giữa mô hình tuyến tính **Baseline Logistic WoE Scorecard (`03a`)** với mô hình phi tuyến **LightGBM (`03b`)** trước khi bước sang tập `Test`, Bảng 4.3 đặt kết quả của hai mô hình cạnh nhau trên **cùng tập `Validation` độc lập** tại ngưỡng tối ưu chi phí $C_{\text{FN}} : C_{\text{FP}} = 5 : 1$.

**Bảng 4.3.** Đối sánh trực tiếp Baseline Logistic + WoE Scorecard (`03a`) và Tuned LightGBM (`03b`) trên tập `Validation`

| Bộ dữ liệu (`Validation`) | Mô hình | Số đặc trưng | Ngưỡng $\tau^*$ | `ROC-AUC` | `PR-AUC` | `Gini` | `KS` | `Log Loss` | `Precision` | `Recall` | `F1` | Chi phí / mẫu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Give Me Some Credit* ($30.002$ mẫu) | Logistic + WoE Scorecard (`03a`, OOF Isotonic) | $6$ | $0{,}1720$ | $0{,}8533$ | $0{,}3495$ | $0{,}7067$ | $0{,}5570$ | $0{,}1825$ | $0{,}3387$ | $0{,}5688$ | $0{,}4246$ | $0{,}2184$ |
| | **LightGBM `shallow_regularized` (`03b`)** | **$19$** | **$0{,}1460$** | **$0{,}8630$** | **$0{,}3885$** | **$0{,}7260$** | **$0{,}5678$** | **$0{,}1789$** | **$0{,}3422$** | **$0{,}5967$** | **$0{,}4350$** | **$0{,}2115$** |
| *Home Credit* ($61.502$ mẫu) | Logistic + WoE Scorecard (`03a`, OOF Sigmoid) | $18$ | $0{,}1550$ | $0{,}7504$ | $0{,}2234$ | $0{,}5008$ | $0{,}3748$ | $0{,}2490$ | $0{,}2396$ | $0{,}3899$ | $0{,}2968$ | $0{,}3462$ |
| | **LightGBM `shallow_regularized` (`03b`)** | **$356$** | **$0{,}1500$** | **$0{,}7727$** | **$0{,}2581$** | **$0{,}5454$** | **$0{,}4091$** | **$0{,}2425$** | **$0{,}2586$** | **$0{,}4195$** | **$0{,}3200$** | **$0{,}3314$** |

Số liệu tại Bảng 4.3 cho thấy mô hình Baseline Scorecard dù chỉ sử dụng $6$ biến đơn điệu trên *Give Me Some Credit* và $18$ biến trên *Home Credit* đã thiết lập một mốc tham chiếu rất vững chắc (`ROC-AUC` đạt $0{,}8533$ và $0{,}7504$, sai số hiệu chỉnh `ECE-10` chỉ ở mức $0{,}0021$–$0{,}0022$, minh họa tại Hình 4.2 và Hình 4.5). Tuy nhiên, khi chuyển sang kiến trúc cây tăng cường LightGBM khai thác trọn vẹn không gian đặc trưng và các tương tác phi tuyến bậc cao, mọi chỉ số đều cải thiện đồng loạt: `PR-AUC` tăng thêm $+3{,}90$ điểm phần trăm trên GMSC ($0{,}3495 \to 0{,}3885$) và $+3{,}47$ điểm phần trăm trên Home Credit ($0{,}2234 \to 0{,}2581$), kéo chi phí sai lầm bình quân mỗi hồ sơ giảm tương ứng từ $0{,}2184$ xuống $0{,}2115$ và từ $0{,}3462$ xuống $0{,}3314$.

![Chẩn đoán phân tách và hiệu chỉnh trên tập Validation của Baseline Scorecard cho Give Me Some Credit](../reports/scorecard/figures/development_give_me_some_credit_scorecard_validation_diagnostics.png)

*Hình 4.2. Đường cong chẩn đoán năng lực phân tách và hiệu chỉnh xác suất trên tập Validation của mô hình Baseline Logistic + WoE Scorecard trên bộ dữ liệu Give Me Some Credit (`reports/scorecard/figures/development_give_me_some_credit_scorecard_validation_diagnostics.png`).*

### 4.2.2. Kết quả đánh giá trên tập Test của Bộ dữ liệu 1 — Give Me Some Credit

Bảng 4.4 tổng hợp toàn bộ kết quả đánh giá độc lập một lần trên tập `Test` ($30.000$ hồ sơ, gồm $27.995$ hồ sơ lớp $0$ và $2.005$ hồ sơ lớp $1$) của các mô hình đã mở khóa đánh giá cuối từ `03b` và `05`, đi kèm các biểu đồ phân tách và hiệu chỉnh tại Hình 4.3 và Hình 4.4.

**Bảng 4.4.** Kết quả định lượng trên tập `Test` ($N = 30.000$) của bộ dữ liệu *Give Me Some Credit*

| Nhánh mô hình & Biến thể | Ngưỡng cắt $\tau$ | `ROC-AUC` | `PR-AUC` | `Gini` | `KS` | `Brier` | `Log Loss` | `Precision` | `Recall` | `F1` | Tổng chi phí ($5\text{FN}+\text{FP}$) | Chi phí / mẫu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM `03b` (Prior Shift, mặc định)** | $0{,}5000$ | **$0{,}8581$** | **$0{,}3855$** | **$0{,}7163$** | **$0{,}5569$** | — | **$0{,}1809$** | **$0{,}5910$** | $0{,}1701$ | $0{,}2641$ | $8.556$ | $0{,}2852$ |
| **LightGBM `03b` (Prior Shift, tối ưu chi phí)** | $0{,}1460$ | **$0{,}8581$** | **$0{,}3855$** | **$0{,}7163$** | **$0{,}5569$** | — | **$0{,}1809$** | $0{,}3368$ | $0{,}5731$ | **$0{,}4242$** | **$6.543$** | **$0{,}2181$** |
| LightGBM `05` (Trước Platt — `raw`)* | $0{,}1274$ | $0{,}8566$ | $0{,}3794$ | $0{,}7131$ | $0{,}5566$ | $0{,}04983$ | $0{,}1815$ | $0{,}3044$ | **$0{,}6055$** | $0{,}4051$ | $6.729$ | $0{,}2243$ |
| LightGBM `05` (Sau hiệu chỉnh `Platt`) | $0{,}1274$ | $0{,}8566$ | $0{,}3794$ | $0{,}7131$ | $0{,}5566$ | **$0{,}04983$** | $0{,}1813$ | $0{,}3067$ | $0{,}6040$ | $0{,}4069$ | $6.707$ | $0{,}2236$ |
| TabNet `05` (Trước Platt — `raw`)* | $0{,}1694$ | $0{,}8464$ | $0{,}3534$ | $0{,}6928$ | $0{,}5446$ | $0{,}05125$ | $0{,}1872$ | $0{,}3631$ | $0{,}4803$ | $0{,}4136$ | $6.899$ | $0{,}2300$ |
| TabNet `05` (Sau hiệu chỉnh `Platt`) | $0{,}1694$ | $0{,}8464$ | $0{,}3534$ | $0{,}6928$ | $0{,}5446$ | $0{,}05124$ | $0{,}1865$ | $0{,}3572$ | $0{,}4873$ | $0{,}4122$ | $6.898$ | $0{,}2299$ |

*\*Ghi chú: Trong Bảng 4.4 và Bảng 4.5, ở nhánh `03b`, cột `PR-AUC` là `Average Precision` chuẩn `scikit-learn`; ở nhánh `05`, `PR-AUC` tích phân hình thang và `Average Precision` chênh lệch không quá $0{,}0006$ (ví dụ trên GMSC LightGBM: `PR-AUC` $= 0{,}3794$, `AP` $= 0{,}3798$). Dòng `raw` trong nhánh `05` dùng cùng ngưỡng chọn từ xác suất Platt để đối chiếu tác động riêng của bước biến đổi xác suất.*

![Bốn góc nhìn phân tách và hiệu chỉnh của mô hình chính LightGBM trên Give Me Some Credit](../reports/lightgbm/figures/lightgbm_give_me_some_credit_curves.png)

*Hình 4.3. Đường cong ROC & Gini (Validation so với Test), đường cong Precision-Recall, biểu đồ tách biệt tích lũy KS và đường cong độ tin cậy của mô hình chính LightGBM (`03b`) trên bộ dữ liệu Give Me Some Credit (`reports/lightgbm/figures/lightgbm_give_me_some_credit_curves.png`).*

![Đối sánh đường cong độ tin cậy trước và sau Platt của LightGBM và TabNet trên Give Me Some Credit](../reports/advanced/figures/give_me_some_credit_reliability.png)

*Hình 4.4. Đường cong độ tin cậy (Reliability Curve) trên tập Test trước và sau hiệu chỉnh Platt của LightGBM và TabNet trên bộ dữ liệu Give Me Some Credit (`reports/advanced/figures/give_me_some_credit_reliability.png`).*

Từ Bảng 4.4 và Hình 4.3–4.4 có thể rút ra ba nhận xét định lượng rõ nét trên *Give Me Some Credit*:
1. **Khả năng tổng quát hóa rất ổn định giữa `Validation` và `Test`:** Mô hình chính LightGBM `03b` đạt `Test ROC-AUC` $= 0{,}8581$ (`Gini` $= 0{,}7163$), `PR-AUC` $= 0{,}3855$ (cao gấp **$5{,}77$ lần** tỷ lệ dương cơ sở $0{,}0668$) và độ tách biệt cực đại `KS` $= 0{,}5569$, bám rất sát mức trên `Validation` (`ROC-AUC` $= 0{,}8630$, `PR-AUC` $= 0{,}3885$), chứng tỏ cơ chế chặn cây nông $15$ lá và dừng sớm đã kiểm soát hoàn toàn hiện tượng quá khớp.
2. **Ưu thế của LightGBM trước TabNet ngay cả trên dữ liệu ít chiều:** Trên không gian $19$ đặc trưng số hóa gọn gàng (nơi TabNet không bị cắt giảm bất kỳ cột đặc trưng nào mà chỉ giới hạn $20.000$ mẫu huấn luyện), TabNet đạt kết quả khá cạnh tranh với `ROC-AUC` $= 0{,}8464$ và `KS` $= 0{,}5446$, nhưng vẫn kém LightGBM `05` $+1{,}02$ điểm phần trăm về `ROC-AUC`, $+2{,}60$ điểm phần trăm về `PR-AUC` ($0{,}3794$ so với $0{,}3534$) và phát sinh tổng chi phí sai lầm cao hơn ($6.898$ so với $6.707$ của LightGBM `05` và **$6.543$** của LightGBM đã tinh chỉnh `03b`).
3. **Chất lượng hiệu chỉnh xác suất:** Nhờ phép dịch chuyển tiên nghiệm giải tích $\Delta = 2{,}6364$ ở `03b` và phép hiệu chỉnh Platt ở `05`, đường cong độ tin cậy trên tập `Test` (Hình 4.3 góc dưới phải và Hình 4.4) bám sát đường chéo lý tưởng $45^\circ$ với `Brier Score` rất thấp ($0{,}0498$ cho LightGBM và $0{,}0512$ cho TabNet); bước Platt giúp giảm nhẹ thêm `Log Loss` cho cả hai mô hình ($0{,}1815 \to 0{,}1813$ và $0{,}1872 \to 0{,}1865$).

### 4.2.3. Kết quả đánh giá trên tập Test của Bộ dữ liệu 2 — Home Credit Default Risk

Trên tập `Test` quy mô lớn của *Home Credit Default Risk* ($61.503$ hồ sơ, gồm $56.538$ hồ sơ lớp $0$ và $4.965$ hồ sơ lớp $1$, không gian $356$ đặc trưng số hóa tổng hợp từ $7$ bảng), kết quả định lượng của các mô hình được trình bày tại Bảng 4.5 và trực quan hóa qua Hình 4.6 – Hình 4.7.

![Chẩn đoán phân tách và hiệu chỉnh trên tập Validation của Baseline Scorecard cho Home Credit](../reports/scorecard/figures/development_home_credit_default_risk_scorecard_validation_diagnostics.png)

*Hình 4.5. Đường cong chẩn đoán năng lực phân tách và hiệu chỉnh xác suất trên tập Validation của mô hình Baseline Logistic + WoE Scorecard trên bộ dữ liệu Home Credit Default Risk (`reports/scorecard/figures/development_home_credit_default_risk_scorecard_validation_diagnostics.png`).*

**Bảng 4.5.** Kết quả định lượng trên tập `Test` ($N = 61.503$) của bộ dữ liệu *Home Credit Default Risk*

| Nhánh mô hình & Biến thể | Ngưỡng cắt $\tau$ | `ROC-AUC` | `PR-AUC` | `Gini` | `KS` | `Brier` | `Log Loss` | `Precision` | `Recall` | `F1` | Tổng chi phí ($5\text{FN}+\text{FP}$) | Chi phí / mẫu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM `03b` (Prior Shift, mặc định)** | $0{,}5000$ | **$0{,}7760$** | **$0{,}2729$** | **$0{,}5521$** | **$0{,}4157$** | — | **$0{,}2407$** | **$0{,}6489$** | $0{,}0171$ | $0{,}0334$ | $24.446$ | $0{,}3975$ |
| **LightGBM `03b` (Prior Shift, tối ưu chi phí)** | $0{,}1500$ | **$0{,}7760$** | **$0{,}2729$** | **$0{,}5521$** | **$0{,}4157$** | — | **$0{,}2407$** | $0{,}2683$ | **$0{,}4284$** | **$0{,}3299$** | **$19.992$** | **$0{,}3251$** |
| LightGBM `05` (Trước Platt — `raw`) | $0{,}1672$ | $0{,}7719$ | $0{,}2650$ | $0{,}5437$ | $0{,}4100$ | **$0{,}06674$** | $0{,}2416$ | $0{,}2767$ | $0{,}3988$ | $0{,}3267$ | $20.100$ | $0{,}3268$ |
| LightGBM `05` (Sau hiệu chỉnh `Platt`) | $0{,}1672$ | $0{,}7719$ | $0{,}2650$ | $0{,}5437$ | $0{,}4100$ | $0{,}06674$ | $0{,}2416$ | $0{,}2789$ | $0{,}3936$ | $0{,}3264$ | $20.108$ | $0{,}3269$ |
| TabNet `05` (Trước Platt — `raw`) | $0{,}1414$ | $0{,}6336$ | $0{,}1388$ | $0{,}2672$ | $0{,}1891$ | $0{,}07288$ | $0{,}2723$ | $0{,}1740$ | $0{,}2149$ | $0{,}1923$ | $24.554$ | $0{,}3992$ |
| TabNet `05` (Sau hiệu chỉnh `Platt`) | $0{,}1414$ | $0{,}6336$ | $0{,}1388$ | $0{,}2672$ | $0{,}1891$ | $0{,}07271$ | $0{,}2717$ | $0{,}1984$ | $0{,}1380$ | $0{,}1627$ | $24.168$ | $0{,}3930$ |

![Bốn góc nhìn phân tách và hiệu chỉnh của mô hình chính LightGBM trên Home Credit Default Risk](../reports/lightgbm/figures/lightgbm_home_credit_default_risk_curves.png)

*Hình 4.6. Đường cong ROC & Gini, đường cong Precision-Recall, biểu đồ tách biệt KS và đường cong độ tin cậy của mô hình chính LightGBM (`03b`) trên bộ dữ liệu Home Credit Default Risk (`reports/lightgbm/figures/lightgbm_home_credit_default_risk_curves.png`).*

![Đối sánh đường cong độ tin cậy trước và sau Platt của LightGBM và TabNet trên Home Credit](../reports/advanced/figures/home_credit_default_risk_reliability.png)

*Hình 4.7. Đường cong độ tin cậy (Reliability Curve) trên tập Test trước và sau hiệu chỉnh Platt của LightGBM và TabNet trên bộ dữ liệu Home Credit Default Risk (`reports/advanced/figures/home_credit_default_risk_reliability.png`).*

Kết quả trên *Home Credit Default Risk* làm nổi bật hai phát hiện thực nghiệm rất đáng chú ý:
1. **Mô hình chính LightGBM `03b` tiếp tục giữ vững ngôi đầu:** Mô hình đạt `Test ROC-AUC` $= 0{,}7760$ (`Gini` $= 0{,}5521$, cao hơn cả mức $0{,}7727$ trên `Validation`), `PR-AUC` $= 0{,}2729$ (gấp **$3{,}38$ lần** tỷ lệ vỡ nợ cơ sở $0{,}0807$), `KS` $= 0{,}4157$ và đạt tổng chi phí thấp nhất trên tập `Test` ($19.992$ đơn vị, tương ứng $0{,}3251$/mẫu). Việc kết hợp cân bằng trọng số mẫu trên tập `Train` với cấu hình `shallow_regularized` ($816$ cây) ở `03b` giúp cải thiện thêm $+0{,}41$ điểm phần trăm `ROC-AUC` và $+0{,}79$ điểm phần trăm `PR-AUC` so với cấu hình LightGBM $250$ cây không trọng số ở `05`.
2. **Khoảng cách hiệu năng giãn rộng mạnh giữa GBDT và TabNet trên dữ liệu đa bảng không đồng nhất:** Trong khi trên GMSC khoảng cách `ROC-AUC` giữa LightGBM và TabNet chỉ là $0{,}0102$, thì trên *Home Credit* khoảng cách này nới rộng lên tới **$+0{,}1383$** (`ROC-AUC` $= 0{,}7719$ so với $0{,}6336$; `PR-AUC` $= 0{,}2650$ gần gấp đôi mức $0{,}1388$ của TabNet). Bên cạnh nguyên nhân khách quan là TabNet bị giới hạn tài nguyên ở $20.000 / 184.506$ mẫu huấn luyện ($10{,}84\%$ dữ liệu) và $64 / 356$ đặc trưng trong tối đa $20$ epoch, kết quả này còn phù hợp với quy luật lý thuyết của Grinsztajn và cộng sự [4]: trên dữ liệu bảng pha trộn giữa các điểm số liên tục, hàng chục cờ chỉ báo thiếu nhị phân và các cột one-hot thưa có tỷ lệ khuyết gốc cao, cơ chế chia nhị phân từng trục của cây tăng cường hiệu quả và bền vững hơn nhiều so với phép chiếu tuyến tính liên tục của mạng nơ-ron. Hình 4.7 cũng cho thấy xác suất thô của TabNet trên Home Credit bị lệch khá mạnh ở vùng dự báo trên $0{,}25$, và bước hiệu chỉnh Platt đã kéo đường cong về gần đường $45^\circ$ hơn (giảm `Log Loss` từ $0{,}2723$ xuống $0{,}2717$ và giảm tổng chi phí từ $24.554$ xuống $24.168$), trong khi xác suất gốc của LightGBM không trọng số vốn đã tự hiệu chỉnh rất sát (`Brier` $= 0{,}06674$) nên Platt gần như không làm thay đổi sai số.

### 4.2.4. Đối chiếu xuyên bộ dữ liệu (Cross-Dataset Analysis)

Đặt kết quả của hai bộ dữ liệu cạnh nhau (Bảng 4.3 – Bảng 4.5), có thể thấy mặt bằng `ROC-AUC` và `KS` trên *Give Me Some Credit* luôn cao hơn đáng kể so với *Home Credit Default Risk* (`ROC-AUC` $0{,}8581$ so với $0{,}7760$; `KS` $0{,}5569$ so với $0{,}4157$). Sự khác biệt này bắt nguồn trực tiếp từ cấu trúc tín hiệu thông tin đã phát hiện ở Chương 2: *Give Me Some Credit* là dữ liệu theo dõi danh mục khách hàng đang sử dụng tín dụng tích cực với $5$ biến hành vi quá hạn và hạn mức có giá trị thông tin đơn biến cực mạnh ($\text{IV}$ từ $0{,}6153$ đến $1{,}4909$); trái lại, *Home Credit* đánh giá rủi ro ngay tại cửa ngõ xin vay cho phân khúc khách hàng ít lịch sử ngân hàng, nơi biến mạnh nhất (`EXT_SOURCE_3`) chỉ có $\text{IV} = 0{,}3350$ và vẫn bị khuyết ở gần $20\%$ hồ sơ, buộc mô hình phải chắt lọc hàng trăm tín hiệu yếu từ lịch sử trả góp, hồ sơ cũ và nhân khẩu học. Chính trên bài toán phức tạp nhiều tín hiệu yếu của *Home Credit*, lợi thế cộng gộp phi tuyến của LightGBM trước Hồi quy Logistic WoE thể hiện rõ hơn hẳn (`ROC-AUC` trên `Validation` vượt $+0{,}0223$ trên Home Credit so với $+0{,}0097$ trên GMSC).

---

## 4.3. Phân tích lỗi và giải thích mô hình

### 4.3.1. Phân tích Ma trận nhầm lẫn, tác động của ngưỡng chi phí và các ca lỗi điển hình

Hình 4.8 và Hình 4.9 minh họa đường cong chi phí kỳ vọng $(5\cdot\text{FN} + 1\cdot\text{FP})/N$ theo ngưỡng cắt $\tau \in [0, 1]$ cùng ma trận nhầm lẫn đối chiếu trực tiếp giữa ngưỡng mặc định $\tau = 0{,}50$ và ngưỡng tối ưu chi phí $\tau^*$ (chọn từ `Validation`) trên tập `Test` của mô hình chính LightGBM `03b`.

![Đường cong chi phí theo ngưỡng và Ma trận nhầm lẫn của LightGBM trên tập Test Give Me Some Credit](../reports/lightgbm/figures/lightgbm_give_me_some_credit_threshold_and_cm.png)

*Hình 4.8. Đường cong chi phí kỳ vọng trên mỗi hồ sơ theo ngưỡng quyết định (trái) và Ma trận nhầm lẫn trên tập Test tại ngưỡng mặc định $0{,}50$ so với ngưỡng tối ưu chi phí $\tau^* = 0{,}1460$ (phải) trên Give Me Some Credit (`reports/lightgbm/figures/lightgbm_give_me_some_credit_threshold_and_cm.png`).*

![Đường cong chi phí theo ngưỡng và Ma trận nhầm lẫn của LightGBM trên tập Test Home Credit](../reports/lightgbm/figures/lightgbm_home_credit_default_risk_threshold_and_cm.png)

*Hình 4.9. Đường cong chi phí kỳ vọng theo ngưỡng quyết định (trái) và Ma trận nhầm lẫn trên tập Test tại ngưỡng mặc định $0{,}50$ so với ngưỡng tối ưu chi phí $\tau^* = 0{,}1500$ (phải) trên Home Credit Default Risk (`reports/lightgbm/figures/lightgbm_home_credit_default_risk_threshold_and_cm.png`).*

Sự dịch chuyển ma trận nhầm lẫn trên tập `Test` chứng minh tính sống còn của bước tối ưu ngưỡng quyết định khi xác suất đã được hiệu chỉnh về phân phối mất cân bằng thực tế:
- **Trên Give Me Some Credit ($2.005$ ca vỡ nợ thực tế trong $30.000$ mẫu Test):** Tại ngưỡng $\tau = 0{,}50$, mặc dù `Precision` đạt $59{,}10\%$ ($\text{FP}$ chỉ $236$ ca), mô hình chỉ bắt được $\text{TP} = 341$ ca vỡ nợ (`Recall` $= 17{,}01\%$) và **bỏ lọt tới $\text{FN} = 1.664$ ca nợ xấu** ($82{,}99\%$ tổng số nợ xấu!). Khi chuyển sang ngưỡng tối ưu chi phí $\tau^* = 0{,}1460$ (rất gần ngưỡng Bayes lý thuyết $1/6 \approx 0{,}1667$), số ca vỡ nợ phát hiện đúng tăng gấp **$3{,}37$ lần** lên $\text{TP} = 1.149$ ca (`Recall` đạt **$57{,}31\%$**, giảm được $808$ ca nợ xấu bị bỏ lọt xuống còn $\text{FN} = 856$). Để đổi lại mức giảm tổn thất tín dụng này, số ca từ chối nhầm khách hàng tốt tăng từ $236$ lên $\text{FP} = 2.263$ ca (`FPR` $= 8{,}08\%$, tức vẫn phê duyệt đúng cho $91{,}92\%$ khách hàng tốt — $\text{TN} = 25.732$), giúp `F1-score` tăng vọt từ $0{,}2641$ lên **$0{,}4242$** và tiết kiệm **$23{,}53\%$** tổng chi phí sai lầm ($8.556 \to 6.543$).
- **Trên Home Credit Default Risk ($4.965$ ca vỡ nợ thực tế trong $61.503$ mẫu Test):** Do phân phối xác suất vỡ nợ trên Home Credit ít cực đoan hơn (rất hiếm hồ sơ có $\hat{p} \ge 0{,}50$), ngưỡng mặc định $\tau = 0{,}50$ gần như tê liệt: mô hình chỉ cảnh báo được đúng $\text{TP} = 85$ ca vỡ nợ (`Recall` vỏn vẹn **$1{,}71\%$**, `F1` $= 0{,}0334$) và **bỏ lọt tới $\text{FN} = 4.880 / 4.965$ ca vỡ nợ**! Khi áp dụng ngưỡng tối ưu $\tau^* = 0{,}1500$, số ca vỡ nợ nhận diện đúng tăng gấp **$25{,}0$ lần** lên $\text{TP} = 2.127$ ca (`Recall` tăng lên **$42{,}84\%$**, `F1` tăng gần $10$ lần lên **$0{,}3299$**, số ca bỏ lọt giảm xuống $\text{FN} = 2.838$) với mức từ chối nhầm được kiểm soát ở $\text{FP} = 5.802 / 56.538$ khách hàng tốt (`FPR` $= 10{,}26\%$, giữ được $\text{TN} = 50.736$), qua đó kéo giảm **$18{,}22\%$** tổng chi phí quy đổi ($24.446 \to 19.992$). Đáng chú ý, trên cả Hình 4.8 lẫn Hình 4.9, điểm đáy của đường cong chi phí trên tập `Validation` trùng khít gần như tuyệt đối với đáy thực tế của đường cong chi phí trên tập `Test`, khẳng định tính bền vững của ngưỡng $\tau^*$.

Để làm rõ nguyên nhân gốc rễ vì sao mô hình vẫn phát sinh các ca lỗi $\text{FN}$ và $\text{FP}$ sau khi đã tối ưu, Bảng 4.6 trích xuất $6$ hồ sơ thực tế từ tập `Test` (lưu trong `reports/advanced/*_individual_explanations.csv`) đại diện cho ba nhóm kết quả: dự đoán đúng nợ xấu (`TP`), bỏ lọt nợ xấu (`FN`) và từ chối nhầm khách hàng trả tốt (`FP`).

**Bảng 4.6.** Phân tích chi tiết $6$ hồ sơ thực tế (`TP`, `FN`, `FP`) trên tập `Test` kèm Top $3$ yếu tố giải thích TreeSHAP

| Bộ dữ liệu & Mã hồ sơ | Nhóm kết quả (`Nhãn thật`) | $\hat{p}_{\text{Platt}}$ (Ngưỡng $\tau^*$) | Quyết định mô phỏng | Top $3$ đặc trưng tác động mạnh nhất (`Giá trị thực` $\mid$ `SHAP log-odds`) |
|---|---|---|---|---|
| **GMSC** `row_id = 113452` | **TP** (`y = 1`) | $0{,}7836$ ($0{,}1274$) | Từ chối *(Đúng)* | 1. `late_count_total = 5,00` ($\text{SHAP} = +2{,}9149$, tăng rủi ro)<br/>2. `credit_utilization = 0,9429` ($\text{SHAP} = +0{,}9484$, tăng rủi ro)<br/>3. `NumberOfTimes90DaysLate = 2,00` ($\text{SHAP} = +0{,}4741$, tăng rủi ro) |
| **GMSC** `row_id = 51196` | **FN — Lỗi loại II** (`y = 1`) | $0{,}0062$ ($0{,}1274$) | Phê duyệt *(Bỏ lọt)* | 1. `credit_utilization = 0,0791` ($\text{SHAP} = -0{,}7204$, giảm rủi ro)<br/>2. `late_count_total = 0,00` ($\text{SHAP} = -0{,}4107$, giảm rủi ro)<br/>3. `MonthlyIncome = 11.066,0` ($\text{SHAP} = -0{,}2862$, giảm rủi ro) |
| **GMSC** `row_id = 129436` | **FP — Lỗi loại I** (`y = 0`) | $0{,}7318$ ($0{,}1274$) | Từ chối *(Nhầm)* | 1. `late_count_total = 5,00` ($\text{SHAP} = +2{,}6799$, tăng rủi ro)<br/>2. `credit_utilization = 1,0834` ($\text{SHAP} = +1{,}4515$, tăng rủi ro)<br/>3. `NumberOfTimes90DaysLate = 2,00` ($\text{SHAP} = +0{,}4683$, tăng rủi ro) |
| **Home Credit** `SK_ID_CURR = 406957` | **TP** (`y = 1`) | $0{,}7119$ ($0{,}1672$) | Từ chối *(Đúng)* | 1. `EXT_SOURCE_2 = 0,1291` ($\text{SHAP} = +0{,}8469$, tăng rủi ro)<br/>2. `previous_refused_rate = 0,7214` ($\text{SHAP} = +0{,}4102$, tăng rủi ro)<br/>3. `installments_late_rate = 0,5000` ($\text{SHAP} = +0{,}3664$, tăng rủi ro) |
| **Home Credit** `SK_ID_CURR = 182037` | **FN — Lỗi loại II** (`y = 1`) | $0{,}0132$ ($0{,}1672$) | Phê duyệt *(Bỏ lọt)* | 1. `EXT_SOURCE_3 = 0,6691` ($\text{SHAP} = -0{,}3175$, giảm rủi ro)<br/>2. `EXT_SOURCE_2 = 0,6265` ($\text{SHAP} = -0{,}2090$, giảm rủi ro)<br/>3. `employment_years = 15,15` ($\text{SHAP} = -0{,}2060$, giảm rủi ro) |
| **Home Credit** `SK_ID_CURR = 418340` | **FP — Lỗi loại I** (`y = 0`) | $0{,}6496$ ($0{,}1672$) | Từ chối *(Nhầm)* | 1. `EXT_SOURCE_3 = 0,0976` ($\text{SHAP} = +1{,}0696$, tăng rủi ro)<br/>2. `EXT_SOURCE_2 = 0,1597` ($\text{SHAP} = +0{,}5919$, tăng rủi ro)<br/>3. `previous_refused_rate = 0,6667` ($\text{SHAP} = +0{,}2589$, tăng rủi ro) |

Phân tích sáu hồ sơ thực tế tại Bảng 4.6 cho thấy phần lớn các ca lỗi của mô hình không phải do lỗi học máy cơ học mà bắt nguồn từ **tính bất định nội tại (*aleatoric uncertainty*)** của hành vi tín dụng theo thời gian:
- **Bản chất các ca bỏ lọt nợ xấu (`FN`):** Hồ sơ `row_id = 51196` (GMSC) tại thời điểm quan sát có thu nhập rất cao ($11.066\text{ USD}$/tháng), chỉ dùng $7{,}91\%$ hạn mức thẻ và chưa từng trễ hạn lần nào; tương tự, hồ sơ `SK_ID_CURR = 182037` (Home Credit) có hơn $15$ năm làm việc ổn định cùng cả hai điểm tín dụng ngoại sinh rất tốt ($> 0{,}62$). Việc họ phát sinh vỡ nợ trong tương lai nhiều khả năng đến từ các cú sốc bất ngờ sau thời điểm nộp hồ sơ (mất việc làm, biến cố sức khỏe, đổ vỡ kinh doanh) — những thông tin hoàn toàn chưa tồn tại trong vector đặc trưng quá khứ $\mathbf{x}_i$.
- **Bản chất các ca từ chối nhầm (`FP`):** Ngược lại, hồ sơ `row_id = 129436` từng trễ hạn từ $5$ lần trở lên (trong đó có $2$ lần quá hạn $\ge 90$ ngày) và đang tiêu vượt hạn mức thẻ ($108{,}34\%$); hồ sơ `SK_ID_CURR = 418340` có điểm ngoại sinh cực thấp ($0{,}0976$) và từng bị từ chối $66{,}67\%$ số đơn xin vay trước đây. Xét trên quy luật thống kê của hàng trăm nghìn khách hàng tương tự, việc mô hình gán xác suất rủi ro $65\%$–$73\%$ và khuyến nghị từ chối là quyết định thận trọng hợp lý về mặt quản trị rủi ro, dù cá nhân khách hàng đó trong thực tế đã nỗ lực xoay xở trả được nợ đúng hạn.

### 4.3.2. Giải thích mô hình toàn cục với Feature Importance và TreeSHAP

Để kiểm chứng xem mô hình cây phi tuyến có dựa trên những quy luật tài chính hợp lý và nhất quán với mô hình Scorecard tuyến tính hay không, Bảng 4.7 thống kê Top $8$ đặc trưng đóng góp tỷ trọng độ lợi tách nút (`% tổng Gain`) lớn nhất của mô hình chính LightGBM `03b`, đối chiếu trực quan cùng biểu đồ Gain (Hình 4.10 – Hình 4.11) và biểu đồ phân bố **TreeSHAP Summary Plot** trên tập `Test` (Hình 4.12 – Hình 4.13).

**Bảng 4.7.** Top $8$ đặc trưng có tỷ trọng đóng góp `% Gain` lớn nhất trong mô hình chính LightGBM (`03b`)

| Hạng | Give Me Some Credit (`Tổng Gain = 432.472,7`) | Tỷ trọng Gain (%) | Home Credit Default Risk (`Tổng Gain = 674.842,7`) | Tỷ trọng Gain (%) |
|:---:|---|---:|---|---:|
| 1 | `late_count_total` *(biến kiến tạo)* | $36{,}68$ | `EXT_SOURCE_3` *(bảng hồ sơ chính)* | $15{,}98$ |
| 2 | `credit_utilization` *(chuẩn hóa hạn mức)* | $29{,}02$ | `EXT_SOURCE_2` *(bảng hồ sơ chính)* | $14{,}61$ |
| 3 | `NumberOfTimes90DaysLate` *(quá hạn nặng)* | $6{,}73$ | `EXT_SOURCE_1` *(bảng hồ sơ chính)* | $5{,}78$ |
| 4 | `age` *(tuổi người vay)* | $5{,}85$ | `employment_years` *(biến kiến tạo thâm niên)* | $3{,}10$ |
| 5 | `dti_proxy` *(biến kiến tạo tỷ lệ nợ)* | $5{,}57$ | `installments_late_rate` *(lịch sử trả góp)* | $2{,}98$ |
| 6 | `MonthlyIncome` *(thu nhập tháng)* | $4{,}31$ | `credit_goods_ratio` *(tỷ số vay / giá hàng)* | $2{,}76$ |
| 7 | `NumberOfOpenCreditLinesAndLoans` | $3{,}99$ | `age_years` *(tuổi quy đổi năm)* | $2{,}70$ |
| 8 | `NumberRealEstateLoansOrLines` | $2{,}29$ | `bureau_debt_to_credit` *(lịch sử bureau)* | $2{,}47$ |

![Top 15 đặc trưng theo tỷ trọng Gain của LightGBM trên Give Me Some Credit](../reports/lightgbm/figures/lightgbm_give_me_some_credit_feature_importance.png)

*Hình 4.10. Top 15 đặc trưng đóng góp lớn nhất theo tỷ trọng tổng Gain của mô hình LightGBM (`03b`) trên Give Me Some Credit (`reports/lightgbm/figures/lightgbm_give_me_some_credit_feature_importance.png`).*

![Top 15 đặc trưng theo tỷ trọng Gain của LightGBM trên Home Credit Default Risk](../reports/lightgbm/figures/lightgbm_home_credit_default_risk_feature_importance.png)

*Hình 4.11. Top 15 đặc trưng đóng góp lớn nhất theo tỷ trọng tổng Gain của mô hình LightGBM (`03b`) trên Home Credit Default Risk (`reports/lightgbm/figures/lightgbm_home_credit_default_risk_feature_importance.png`).*

![Biểu đồ tổng hợp giá trị TreeSHAP trên tập Test của Give Me Some Credit](../reports/advanced/figures/give_me_some_credit_shap_summary.png)

*Hình 4.12. Biểu đồ phân bố giá trị TreeSHAP (trên không gian log-odds gốc) của 15 đặc trưng quan trọng nhất trên tập Test bộ dữ liệu Give Me Some Credit (`reports/advanced/figures/give_me_some_credit_shap_summary.png`).*

![Biểu đồ tổng hợp giá trị TreeSHAP trên tập Test của Home Credit Default Risk](../reports/advanced/figures/home_credit_default_risk_shap_summary.png)

*Hình 4.13. Biểu đồ phân bố giá trị TreeSHAP (trên không gian log-odds gốc) của 15 đặc trưng quan trọng nhất trên tập Test bộ dữ liệu Home Credit Default Risk (`reports/advanced/figures/home_credit_default_risk_shap_summary.png`).*

Sự hội tụ giữa Gain Importance, bảng chọn biến của Scorecard và biểu đồ SHAP Beeswarm cho thấy bức tranh giải thích rất nhất quán:
1. **Trên Give Me Some Credit (Hình 4.10 & Hình 4.12):** Chỉ riêng hai đặc trưng đã được làm sạch và kiến tạo ở Chương 2 là tổng số lần trễ hạn `late_count_total` ($36{,}68\%$) và mức sử dụng hạn mức tín chấp `credit_utilization` ($29{,}02\%$) đã nắm giữ **$65{,}70\%$** tổng độ lợi phân tách của toàn mô hình; năm đặc trưng đứng đầu trong Bảng 4.7 trùng khớp hoàn toàn với $5/6$ biến được quy tắc *One-Standard-Error* giữ lại trong bảng điểm Logistic Scorecard. Trên biểu đồ SHAP (Hình 4.12), các chấm màu đỏ (giá trị cao) của `credit_utilization`, `late_count_total` và `NumberOfTimes90DaysLate` kéo dài mạnh về phía dương trục hoành (làm tăng mạnh log-odds vỡ nợ), trong khi các chấm đỏ của `age` và `MonthlyIncome` nằm về phía âm trục hoành (tuổi càng trưởng thành và thu nhập càng cao giúp giảm rủi ro dự báo).
2. **Trên Home Credit Default Risk (Hình 4.11 & Hình 4.13):** Ba nguồn điểm tham chiếu bên ngoài `EXT_SOURCE_3`, `EXT_SOURCE_2`, `EXT_SOURCE_1` chiếm tổng cộng **$36{,}37\%$** độ lợi tách nút, với dải màu trên Hình 4.13 phân cực rõ ràng (điểm `EXT_SOURCE` thấp màu xanh đẩy mạnh SHAP sang dương; điểm cao màu đỏ kéo SHAP sang âm). Ngay phía sau ba điểm ngoại sinh là sự góp mặt dày đặc của các đặc trưng kiến tạo từ Chương 2: thâm niên làm việc `employment_years` ($3{,}10\%$), tỷ lệ kỳ trả góp trễ hạn `installments_late_rate` ($2{,}98\%$), tỷ số số tiền vay trên giá trị hàng mua `credit_goods_ratio` ($2{,}76\%$, phản ánh rủi ro tăng khi khách hàng vay vượt giá trị tài sản đảm bảo/hàng hóa), tuổi `age_years` ($2{,}70\%$), tỷ lệ dư nợ tại tổ chức khác `bureau_debt_to_credit` ($2{,}47\%$) và mức sử dụng thẻ tín dụng cũ `card_utilization` ($1{,}90\%$). Điều này khẳng định việc trích xuất đặc trưng hành vi từ $6$ bảng lịch sử đã đóng góp trực tiếp vào năng lực phân tách vượt trội của mô hình.

Đúng như nguyên tắc phương pháp luận đã nêu ở Chương 1, các biểu đồ trên mô tả đóng góp cộng tính của từng thuộc tính vào biên **log-odds của mô hình LightGBM trước bước Platt Scaling**, không phân rã tuyến tính trực tiếp xác suất sau hiệu chỉnh và không được diễn giải như hiệu ứng nhân quả khi can thiệp thay đổi thuộc tính khách hàng.

### 4.3.3. Kiểm toán độ chênh lệch theo phân nhóm khách hàng (Fairness Audit)

Để đánh giá mức độ biến thiên của quyết định phê duyệt mô phỏng ($\hat{p}_{\text{Platt}} < \tau^*$) và sai số dự báo giữa các tầng lớp khách hàng trên tập `Test` (sử dụng mô hình LightGBM đã hiệu chỉnh Platt từ nhánh `05`), Bảng 4.8 tổng hợp chi tiết kết quả kiểm toán theo nhóm tuổi (`age_group` trên cả hai bộ dữ liệu), giới tính (`gender`) và điểm xếp hạng khu vực cư trú (`region_rating` trên *Home Credit*), đi kèm biểu đồ tỷ lệ phê duyệt tại Hình 4.14 và Hình 4.15.

**Bảng 4.8.** Kết quả kiểm toán theo nhóm khách hàng trên tập `Test` của hai bộ dữ liệu (từ `reports/advanced/*_fairness.csv`)

| Bộ dữ liệu & Thuộc tính | Nhóm khách hàng | Số mẫu Test ($n$) | Tỷ lệ vỡ nợ thực tế (%) | Tỷ lệ phê duyệt mô phỏng (%) | `TPR` phát hiện nợ xấu (%) | `FPR` từ chối nhầm (%) | `Brier Score` | Biên độ lệch phê duyệt ($\max - \min$)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **GMSC** — `age_group` | $[0, \, 25)$ tuổi | $437$ | $11{,}90$ | $79{,}41$ | $63{,}46$ | $14{,}81$ | $0{,}0867$ | **$20{,}35$ điểm %** ($0{,}2035$) |
| | $[25, \, 35)$ tuổi | $3.500$ | $11{,}66$ | **$75{,}71$** | $65{,}20$ | $18{,}89$ | $0{,}0826$ | |
| | $[35, \, 45)$ tuổi | $5.686$ | $9{,}15$ | $80{,}39$ | $67{,}88$ | $14{,}75$ | $0{,}0651$ | |
| | $[45, \, 55)$ tuổi | $7.390$ | $7{,}40$ | $85{,}24$ | $59{,}78$ | $11{,}16$ | $0{,}0563$ | |
| | $[55, \, 65)$ tuổi | $6.856$ | $4{,}68$ | $91{,}82$ | $51{,}71$ | $6{,}04$ | $0{,}0369$ | |
| | $[65, \, \infty)$ tuổi | $6.131$ | $2{,}56$ | **$96{,}07$** | $42{,}04$ | $2{,}93$ | $0{,}0211$ | |
| **Home Credit** — `age_group` | $[0, \, 25)$ tuổi | $2.392$ | $11{,}71$ | **$75{,}71$** | $52{,}50$ | $20{,}55$ | $0{,}0947$ | **$23{,}38$ điểm %** ($0{,}2338$) |
| | $[25, \, 35)$ tuổi | $14.368$ | $10{,}53$ | $81{,}31$ | $51{,}22$ | $14{,}86$ | $0{,}0834$ | |
| | $[35, \, 45)$ tuổi | $16.889$ | $8{,}28$ | $88{,}26$ | $38{,}46$ | $9{,}32$ | $0{,}0684$ | |
| | $[45, \, 55)$ tuổi | $14.039$ | $7{,}34$ | $91{,}06$ | $34{,}95$ | $6{,}88$ | $0{,}0613$ | |
| | $[55, \, 65)$ tuổi | $12.165$ | $5{,}62$ | $95{,}98$ | $19{,}30$ | $3{,}11$ | $0{,}0501$ | |
| | $[65, \, \infty)$ tuổi | $1.650$ | $3{,}58$ | **$99{,}09$** | $3{,}39$ | $0{,}82$ | $0{,}0340$ | |
| **Home Credit** — `gender` | Nữ (`F`) | $40.561$ | $6{,}99$ | **$91{,}12$** | $33{,}18$ | $7{,}05$ | $0{,}0593$ | **$7{,}39$ điểm %** ($0{,}0739$) |
| | Nam (`M`) | $20.940$ | $10{,}17$ | **$83{,}73$** | $47{,}58$ | $12{,}73$ | $0{,}0811$ | |
| | Khuyết (`Missing`)* | $2$ | $0{,}00$ | $100{,}00$ | — | $0{,}00$ | $0{,}0134$ | *(Loại do $n < 30$)* |
| **Home Credit** — `region_rating` | Vùng hạng `1` | $6.442$ | $4{,}70$ | **$95{,}28$** | $22{,}11$ | $3{,}86$ | $0{,}0420$ | **$14{,}35$ điểm %** ($0{,}1435$) |
| | Vùng hạng `2` | $45.353$ | $7{,}92$ | $89{,}30$ | $37{,}37$ | $8{,}40$ | $0{,}0660$ | |
| | Vùng hạng `3` | $9.708$ | $11{,}00$ | **$80{,}93$** | $50{,}94$ | $15{,}13$ | $0{,}0865$ | |

*\*Ghi chú: Biên độ lệch phê duyệt ($\max - \min$) chỉ tính giữa các nhóm có quy mô tối thiểu $n \ge 30$ hồ sơ (`small_group = False`) để tránh sai lệch mẫu nhỏ.*

![Tỷ lệ phê duyệt mô phỏng theo nhóm tuổi trên tập Test của Give Me Some Credit](../reports/advanced/figures/give_me_some_credit_fairness_age_group.png)

*Hình 4.14. Tỷ lệ phê duyệt mô phỏng theo các phân nhóm tuổi trên tập Test của bộ dữ liệu Give Me Some Credit (`reports/advanced/figures/give_me_some_credit_fairness_age_group.png`).*

![Tỷ lệ phê duyệt mô phỏng theo giới tính trên tập Test của Home Credit Default Risk](../reports/advanced/figures/home_credit_default_risk_fairness_gender.png)

*Hình 4.15. Tỷ lệ phê duyệt mô phỏng theo giới tính trên tập Test của bộ dữ liệu Home Credit Default Risk (`reports/advanced/figures/home_credit_default_risk_fairness_gender.png`).*

Số liệu kiểm toán tại Bảng 4.8 làm sáng tỏ mối quan hệ đặc trưng giữa **tính hiệu chỉnh xác suất theo nhóm (*Group Calibration*)** và **độ chênh lệch tỷ lệ phê duyệt (*Demographic Disparity*)** khi áp dụng chung một ngưỡng cắt $\tau^*$:
- **Theo nhóm tuổi trên cả hai bộ dữ liệu:** Biên độ chênh lệch tỷ lệ phê duyệt đạt $20{,}35$ điểm phần trăm trên GMSC và $23{,}38$ điểm phần trăm trên Home Credit. Đối chiếu với cột tỷ lệ vỡ nợ thực tế cho thấy sự chênh lệch này phản ánh sát đường dốc rủi ro cơ sở trong dữ liệu lịch sử: nhóm khách hàng trẻ dưới $35$ tuổi có tần suất vỡ nợ thực tế cao gấp $3{,}3$ đến $4{,}6$ lần nhóm từ $65$ tuổi trở lên ($11{,}66\%$–$11{,}90\%$ so với $2{,}56\%$ trên GMSC; $10{,}53\%$–$11{,}71\%$ so với $3{,}58\%$ trên Home Credit). Hệ quả là tại cùng một ngưỡng cắt toàn cục, nhóm khách hàng trẻ đạt độ nhạy phát hiện nợ xấu `TPR` cao hơn nhưng đồng thời cũng chịu tỷ lệ từ chối nhầm `FPR` cao hơn ($18{,}89\%$–$20{,}55\%$) so với nhóm lớn tuổi ($0{,}82\%$–$2{,}93\%$).
- **Theo giới tính và xếp hạng vùng trên Home Credit:** Tỷ lệ phê duyệt mô phỏng ở nhóm Nữ đạt $91{,}12\%$, cao hơn $7{,}39$ điểm phần trăm so với nhóm Nam ($83{,}73\%$), tương ứng với việc tỷ lệ vỡ nợ thực tế trên tập `Test` của Nam cao hơn Nữ ($10{,}17\%$ so với $6{,}99\%$); tương tự, khách hàng cư trú tại vùng hạng `1` (tỷ lệ vỡ nợ thực $4{,}70\%$) có tỷ lệ phê duyệt $95{,}28\%$, cao hơn $14{,}35$ điểm phần trăm so với vùng hạng `3` (nơi tỷ lệ vỡ nợ thực lên tới $11{,}00\%$).

Các phép đo kiểm toán trên mang bản chất mô tả thống kê khách quan trên tập `Test`: chúng giúp minh bạch hóa tác động phân phối của ngưỡng quyết định lên từng nhóm dân cư trước khi xem xét bất kỳ ứng dụng thực tế nào, đồng thời nhắc nhở rằng nếu một hệ thống tín dụng thực thụ chịu ràng buộc pháp lý về bình đẳng cơ hội hoặc cấm sử dụng trực tiếp biến nhạy cảm (`CODE_GENDER`, `age`), tổ chức triển khai sẽ cần loại bỏ biến nhạy cảm, kiểm soát biến đại diện gián tiếp (*proxy variables*) và cân nhắc hiệu chỉnh ngưỡng hậu xử lý theo tiêu chuẩn tuân thủ của cơ quan quản lý.

<div style="page-break-after: always;"></div>

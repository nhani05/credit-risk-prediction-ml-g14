# CHƯƠNG 1: CƠ SỞ LÝ THUYẾT

Chương này trình bày nền tảng lý thuyết phục vụ trực tiếp cho quá trình thiết kế quy trình thực nghiệm ở các chương sau. Nội dung chương đi từ bản chất nghiệp vụ và các hướng tiếp cận mô hình hóa rủi ro tín dụng trên dữ liệu dạng bảng, tiếp nối bằng cơ sở toán học, hàm mất mát và cơ chế vận hành của ba thuật toán sử dụng trong đề tài (Hồi quy Logistic quy đổi bảng điểm, LightGBM và TabNet), cuối cùng hệ thống hóa các kỹ thuật tiền xử lý đặc thù cùng bộ độ đo đánh giá trong điều kiện mất cân bằng lớp.

---

## 1.1. Tổng quan bài toán và các hướng tiếp cận liên quan

### 1.1.1. Bài toán đánh giá rủi ro tín dụng dưới góc độ Học máy

Trong hoạt động tài chính – ngân hàng, **rủi ro tín dụng** (*Credit Risk*) là rủi ro phát sinh khi bên vay không thực hiện đầy đủ hoặc đúng hạn nghĩa vụ trả nợ gốc và lãi theo hợp đồng đã cam kết [8, 9]. Tùy theo giai đoạn trong vòng đời khoản vay, nghiệp vụ chấm điểm tín dụng (*Credit Scoring*) thường được chia thành hai bài toán chính: **chấm điểm thẩm định hồ sơ** (*Application Scoring*), đánh giá rủi ro tại thời điểm khách hàng nộp đơn xin vay dựa trên thông tin nhân khẩu học, năng lực tài chính và lịch sử tín dụng sẵn có; và **chấm điểm hành vi** (*Behavioral Scoring*), theo dõi động thái giao dịch, trả góp của khách hàng hiện hữu để quản trị hạn mức hoặc cảnh báo sớm nợ quá hạn. Hai bộ dữ liệu thực nghiệm trong đề tài thuộc nhóm chấm điểm thẩm định hồ sơ kết hợp các đặc trưng tóm tắt hành vi thanh toán trong quá khứ.

Theo khung quản trị rủi ro hiện đại (như hiệp ước Basel II/III), tổn thất kỳ vọng (*Expected Loss* — $\text{EL}$) của một khoản cấp tín dụng được phân rã thành ba thành phần cơ bản [8]:

$$\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD} \tag{1.1}$$

trong đó $\text{PD}$ (*Probability of Default*) là xác suất khách hàng vỡ nợ trong một khung thời gian xác định, $\text{LGD}$ (*Loss Given Default*) là tỷ lệ tổn thất ròng trên dư nợ khi sự kiện vỡ nợ xảy ra, và $\text{EAD}$ (*Exposure at Default*) là tổng dư nợ phơi nhiễm rủi ro tại thời điểm vỡ nợ. Trong ba tham số trên, ước lượng chính xác $\text{PD}$ là bài toán trung tâm của khâu xét duyệt tín dụng tự động và cũng là mục tiêu nghiên cứu của đề tài này.

Khi ánh xạ sang bài toán Học máy có giám sát, tập dữ liệu lịch sử gồm $N$ hồ sơ đã biết kết quả thanh toán được biểu diễn dưới dạng $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, với vector đặc trưng $\mathbf{x}_i = (x_{i1}, x_{i2}, \dots, x_{id})^\top \in \mathcal{X} \subseteq \mathbb{R}^d$ và biến mục tiêu nhị phân $y_i \in \{0, 1\}$. Theo quy ước xuyên suốt báo cáo:
- $y_i = 1$ (*Event / Bad*): hồ sơ phát sinh sự kiện vỡ nợ hoặc quá hạn nghiêm trọng theo định nghĩa của từng tập dữ liệu.
- $y_i = 0$ (*Non-event / Good*): hồ sơ thực hiện nghĩa vụ trả nợ bình thường.

Khác với các bài toán phân loại nhị phân thông thường chỉ cần dự đoán nhãn cứng $\hat{y}_i \in \{0, 1\}$, bài toán đánh giá rủi ro tín dụng đặt ra ba yêu cầu gắn kết chặt chẽ với nhau:
1. **Khả năng phân tách thứ bậc rủi ro (*Rank-ordering / Discrimination*):** Mô hình phải gán điểm rủi ro cao hơn cho các hồ sơ thực sự vỡ nợ so với các hồ sơ an toàn để phân tầng danh mục khách hàng.
2. **Độ tin cậy của xác suất dự báo (*Calibration*):** Giá trị đầu ra $\hat{p}_i = P(y_i = 1 \mid \mathbf{x}_i)$ cần phản ánh sát tần suất vỡ nợ thực nghiệm nhằm phục vụ tính toán tổn thất kỳ vọng và thiết lập ngưỡng cắt theo chi phí kinh tế.
3. **Khả năng diễn giải (*Interpretability*):** Tổ chức cấp tín dụng cần lý giải được những yếu tố nào làm tăng hoặc giảm mức độ rủi ro của từng hồ sơ cụ thể để phục vụ kiểm định mô hình và giải trình quy trình thẩm định.

### 1.1.2. Các hướng tiếp cận liên quan trên dữ liệu tín dụng dạng bảng

Lịch sử phát triển các mô hình dự đoán rủi ro tín dụng trên dữ liệu cấu trúc dạng bảng (*Tabular Data*) ghi nhận ba nhóm hướng tiếp cận tiêu biểu, phản ánh sự chuyển dịch từ các mô hình tham số tuyến tính sang học tập hợp phi tuyến và học biểu diễn sâu:

- **Hướng tiếp cận thống kê truyền thống và Bảng điểm tín dụng (*Credit Scorecard*):** Từ các phương pháp phân tích phân biệt tuyến tính ban đầu, Hồi quy Logistic kết hợp rời rạc hóa biến (*Binning*) và mã hóa trọng số bằng chứng (*Weight of Evidence* — WoE) đã trở thành chuẩn mực công nghiệp trong nhiều thập kỷ [8, 9]. Bằng cách biến đổi từng khoảng giá trị của đặc trưng sang thang log-odds thực nghiệm, mô hình xử lý tự nhiên cả giá trị khuyết thiếu lẫn ngoại lai, đồng thời cho phép quy đổi toàn bộ hàm quyết định thành một bảng cộng điểm nguyên trực quan. Điểm hạn chế của hướng tiếp cận này là giả định cộng tính tuyến tính trên không gian WoE, khiến mô hình khó tự động nắm bắt các tương tác bậc cao giữa hàng trăm biến lịch sử nếu không được chuyên gia thiết kế đặc trưng chéo thủ công.
- **Hướng tiếp cận cây quyết định tăng cường (*Gradient Boosted Decision Trees* — GBDT):** Các thuật toán GBDT hiện đại như XGBoost, LightGBM [5] và CatBoost xây dựng một tập hợp tuần tự các cây hồi quy nông để xấp xỉ gradient âm của hàm mất mát. Nhiều nghiên cứu thực nghiệm quy mô lớn trên dữ liệu dạng bảng chỉ ra rằng các họ mô hình dựa trên cây quyết định vẫn duy trì ưu thế vượt trội khi dữ liệu có thuộc tính không đồng nhất, phân phối lệch nặng, chứa nhiều biến không liên quan và có ranh giới quyết định bất quy tắc theo từng ngưỡng trục tọa độ [4]. Trong lĩnh vực tín dụng, LightGBM đặc biệt phù hợp nhờ khả năng tự học nhánh rẽ cho giá trị khuyết thiếu (`NaN`) và tốc độ huấn luyện nhanh trên hàng trăm nghìn bản ghi. Đổi lại, GBDT là mô hình hộp đen phi tuyến nên cần kết hợp các phương pháp hậu giải thích như SHAP [6] và hiệu chỉnh xác suất sau huấn luyện.
- **Hướng tiếp cận Học sâu cho dữ liệu bảng (*Deep Tabular Learning*):** Lấy cảm hứng từ thành công của mạng nơ-ron sâu trên ảnh và ngôn ngữ, nhiều kiến trúc chuyên biệt cho dữ liệu bảng đã được đề xuất như TabNet [3], NODE hay FT-Transformer. Trong đó, TabNet đưa cơ chế chú ý tuần tự thưa (*Sequential Sparse Attention*) vào mạng nơ-ron nhằm mô phỏng hành vi chọn lọc đặc trưng theo từng bước giống cây quyết định nhưng vẫn huấn luyện đầu-cuối bằng lan truyền ngược. Dù mang lại góc nhìn đối sánh đáng chú ý về khả năng học biểu diễn và giải thích qua mặt nạ chú ý, các mạng học sâu trên dữ liệu bảng thường nhạy cảm với siêu tham số, yêu cầu chuẩn hóa đầu vào không có giá trị khuyết và tiêu tốn tài nguyên tính toán lớn hơn đáng kể so với GBDT [4].

Việc đặt cả ba đại diện — **Logistic Regression + WoE Scorecard**, **LightGBM** và **TabNet** — vào cùng một khung thực nghiệm giúp đề tài đánh giá khách quan sự đánh đổi giữa độ chính xác phân tách, chất lượng xác suất, chi phí tính toán và tính minh bạch diễn giải.

---

## 1.2. Các thuật toán Học máy sử dụng trong thực nghiệm

### 1.2.1. Hồi quy Logistic và mô hình Bảng điểm tín dụng (Credit Scorecard)

#### a) Mô hình hóa xác suất và hàm mất mát

Giả sử mỗi hồ sơ khách hàng $\mathbf{x}_i \in \mathbb{R}^d$ đã được ánh xạ sang vector đặc trưng mã hóa WoE $\mathbf{z}_i = (z_{i1}, z_{i2}, \dots, z_{im})^\top \in \mathbb{R}^m$ thông qua $m$ đặc trưng được chọn lọc. Hồi quy Logistic mô hình hóa xác suất vỡ nợ hậu nghiệm $p_i = P(y_i = 1 \mid \mathbf{z}_i)$ bằng cách đưa tổ hợp tuyến tính của các đặc trưng qua hàm kích hoạt Sigmoid $\sigma(u) = (1 + e^{-u})^{-1}$:

$$p_i = P(y_i = 1 \mid \mathbf{z}_i) = \sigma(\mathbf{w}^\top \mathbf{z}_i + b) = \frac{1}{1 + \exp\left(-(\mathbf{w}^\top \mathbf{z}_i + b)\right)} \tag{1.2}$$

với $\mathbf{w} = (w_1, w_2, \dots, w_m)^\top \in \mathbb{R}^m$ là vector hệ số hồi quy và $b \in \mathbb{R}$ là hệ số chệch (*intercept*). Lấy logarit tự nhiên tỷ số chênh (*odds*) của sự kiện vỡ nợ, mô hình trở thành hàm tuyến tính trên không gian log-odds:

$$\ln\left(\frac{p_i}{1 - p_i}\right) = b + \sum_{j=1}^m w_j z_{ij} \tag{1.3}$$

Để ước lượng bộ tham số $(\mathbf{w}, b)$ trên tập huấn luyện mất cân bằng lớp, hàm mục tiêu sử dụng hàm mất mát **Binary Cross-Entropy có trọng số** kết hợp số hạng điều chuẩn (*regularization*) theo tham số nghịch đảo cường độ điều chuẩn $C > 0$ (tương thích trực tiếp với cài đặt `LogisticRegression` trong thư viện `scikit-learn`):

$$\mathcal{L}_{\text{LR}}(\mathbf{w}, b) = - C \sum_{i=1}^N \omega_{y_i} \left[ y_i \ln p_i + (1 - y_i) \ln(1 - p_i) \right] + \Omega(\mathbf{w}) \tag{1.4}$$

trong đó $\omega_{y_i} > 0$ là trọng số gán cho lớp của mẫu thứ $i$ (bằng $1$ nếu không cân bằng trọng số, hoặc tỷ lệ nghịch với tần suất lớp $\omega_c = \frac{N}{2 N_c}$ với $c \in \{0, 1\}$ ở chế độ `balanced`), còn $\Omega(\mathbf{w})$ là hàm phạt chuẩn $L_1$ hoặc $L_2$:

$$\Omega(\mathbf{w}) = \begin{cases} \|\mathbf{w}\|_1 = \sum_{j=1}^m |w_j| & \text{(điều chuẩn } L_1 \text{ — Lasso)}, \\[4pt] \frac{1}{2}\|\mathbf{w}\|_2^2 = \frac{1}{2}\sum_{j=1}^m w_j^2 & \text{(điều chuẩn } L_2 \text{ — Ridge)}. \end{cases} \tag{1.5}$$

Điều chuẩn $L_1$ có xu hướng ép hệ số của các đặc trưng dư thừa về đúng bằng $0$, hỗ trợ thu gọn số lượng biến đưa vào bảng điểm, trong khi điều chuẩn $L_2$ làm co đồng đều biên độ các hệ số khi xuất hiện tương quan giữa các biến.

#### b) Ràng buộc nhất quán dấu và kiểm soát đa cộng tuyến

Trong mô hình Scorecard tiêu chuẩn, khi giá trị mã hóa $\text{WoE}$ được định nghĩa theo tỷ lệ nhóm tốt trên nhóm xấu $\text{WoE} = \ln(\%\text{Good} / \%\text{Bad})$ (chi tiết tại Mục 1.3.1), giỏ có chất lượng tín dụng càng tốt sẽ có $\text{WoE}$ càng lớn, đồng nghĩa xác suất vỡ nợ $p_i$ phải càng giảm. Theo Công thức (1.3), điều này đòi hỏi mọi hệ số hồi quy đưa vào bảng điểm phải thỏa mãn điều kiện **nhất quán dấu âm** ($w_j < 0, \forall j = 1, \dots, m$). Nếu một đặc trưng xuất hiện hệ số $w_j \ge 0$ do cộng tuyến với các biến khác, điểm thành phần của biến đó sẽ đảo chiều trái với trực giác rủi ro đơn biến. Do vậy, quy trình xây dựng Scorecard kết hợp kiểm tra nhân tử phóng đại phương sai (**VIF** — *Variance Inflation Factor*):

$$\text{VIF}_j = \frac{1}{1 - R_j^2} \tag{1.6}$$

(với $R_j^2$ là hệ số xác định khi hồi quy tuyến tính biến $z_j$ theo $m - 1$ biến còn lại, hoặc tính tương đương từ phần tử đường chéo thứ $j$ của ma trận nghịch đảo ma trận tương quan) cùng cơ chế loại bỏ lặp các biến vi phạm dấu ($w_j \ge 0$) để đảm bảo tính ổn định chiều tác động của bảng điểm.

#### c) Cơ chế quy đổi tuyến tính sang thang điểm tín dụng (Scorecard Scaling)

Để chuyển xác suất vỡ nợ sang thang điểm tín dụng thân thiện với nghiệp vụ thẩm định (điểm càng cao thì khách hàng càng an toàn), điểm số $\text{Score}_i$ được định nghĩa là hàm bậc nhất theo logarit tỷ số chênh **Tốt / Xấu** ($\text{Odds}_{\text{good/bad}} = \frac{1 - p_i}{p_i}$) [8]:

$$\text{Score}_i = \text{Offset} + \text{Factor} \cdot \ln\left(\frac{1 - p_i}{p_i}\right) = \text{Offset} - \text{Factor} \cdot \ln\left(\frac{p_i}{1 - p_i}\right) \tag{1.7}$$

Hai hằng số thang đo $\text{Offset}$ và $\text{Factor}$ được xác định duy nhất từ ba tham số thiết kế bảng điểm:
- $P_0$ (`Base Score`): mức điểm neo tham chiếu (ví dụ $P_0 = 600$ điểm).
- $\theta_0$ (`Base Odds`): tỷ lệ $\text{Good} / \text{Bad}$ tại mức điểm $P_0$ (ví dụ $\theta_0 = 50$, tương ứng $50$ khách hàng tốt trên $1$ khách hàng xấu).
- $\text{PDO}$ (*Points to Double the Odds*): số điểm tăng thêm khi tỷ lệ $\text{Good} / \text{Bad}$ tăng gấp đôi (ví dụ $\text{PDO} = 20$ điểm).

Từ hệ hai phương trình $P_0 = \text{Offset} + \text{Factor} \cdot \ln \theta_0$ và $P_0 + \text{PDO} = \text{Offset} + \text{Factor} \cdot \ln(2\theta_0)$, ta suy ra:

$$\text{Factor} = \frac{\text{PDO}}{\ln 2}, \qquad \text{Offset} = P_0 - \text{Factor} \cdot \ln \theta_0 \tag{1.8}$$

Thay biểu thức log-odds ở Công thức (1.3) vào Công thức (1.7), tổng điểm tín dụng của một hồ sơ phân rã hoàn toàn thành tổng của điểm cơ sở và điểm thành phần của từng đặc trưng:

$$\text{Score}_i = \underbrace{(\text{Offset} - \text{Factor} \cdot b)}_{\text{Base Points}} + \sum_{j=1}^m \underbrace{\left(-\text{Factor} \cdot w_j \cdot z_{ij}\right)}_{\text{Points}_{ij}} \tag{1.9}$$

Nhờ $w_j < 0$ và $\text{Factor} > 0$, đại lượng $-\text{Factor} \cdot w_j$ luôn mang dấu dương: khách hàng rơi vào giỏ có $\text{WoE} > 0$ (an toàn hơn trung bình) sẽ được cộng thêm điểm so với điểm cơ sở, và rơi vào giỏ có $\text{WoE} < 0$ (rủi ro hơn trung bình) sẽ bị trừ điểm.

---

### 1.2.2. Thuật toán LightGBM (Light Gradient Boosting Machine)

#### a) Mô hình cây tăng cường cộng tính và khai triển hàm mất mát bậc hai

LightGBM [5] là thuật toán hiện thực hóa khung **Gradient Boosted Decision Trees (GBDT)** với hiệu năng cao. Mô hình xây dựng tuần tự một tổ hợp gồm $M$ cây quyết định hồi quy $\{f_1, f_2, \dots, f_M\}$ để dự đoán giá trị biên log-odds (*raw margin*) $\hat{f}_i^{(M)}$ cho từng mẫu $\mathbf{x}_i$:

$$\hat{f}_i^{(M)} = \sum_{m=1}^M f_m(\mathbf{x}_i) = \hat{f}_i^{(M-1)} + \eta \, f_M(\mathbf{x}_i), \qquad \hat{p}_i = \sigma\left(\hat{f}_i^{(M)}\right) \tag{1.10}$$

trong đó $\eta \in (0, 1]$ là tốc độ học (*learning rate*) đóng vai trò co nhỏ bước cập nhật nhằm hạn chế quá khớp, và mỗi cây $f_m(\mathbf{x}) = v_{q(\mathbf{x})}$ ánh xạ mẫu $\mathbf{x}$ vào một trong $J$ nút lá thông qua cấu trúc phân nhánh $q: \mathbb{R}^d \to \{1, 2, \dots, J\}$ với vector giá trị lá $\mathbf{v} \in \mathbb{R}^J$.

Tại vòng lặp thứ $t$, khi cố định dự đoán tích lũy từ các cây trước $\hat{f}_i^{(t-1)}$, cây mới $f_t$ được học để cực tiểu hóa hàm mục tiêu đã điều chuẩn:

$$\mathcal{L}^{(t)} = \sum_{i=1}^N \omega_i \, \ell\left(y_i, \hat{f}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) + \Omega(f_t) \tag{1.11}$$

với $\omega_i > 0$ là trọng số mẫu, $\ell(y, \hat{f}) = -y \hat{f} + \ln(1 + e^{\hat{f}})$ là hàm mất mát log-loss nhị phân theo biên log-odds, và hàm phạt độ phức tạp của cây gồm cả chuẩn $L_1$ ($\lambda_1 \ge 0$), chuẩn $L_2$ ($\lambda_2 \ge 0$) trên trọng số nút lá lẫn phạt số lượng lá ($\gamma \ge 0$):

$$\Omega(f_t) = \gamma J + \lambda_1 \sum_{j=1}^J |v_j| + \frac{1}{2}\lambda_2 \sum_{j=1}^J v_j^2 \tag{1.12}$$

Áp dụng khai triển Taylor bậc hai cho hàm mất mát quanh điểm $\hat{f}_i^{(t-1)}$, ký hiệu đạo hàm bậc nhất (gradient) và đạo hàm bậc hai (Hessian) có trọng số của mẫu thứ $i$ đối với hàm log-loss nhị phân lần lượt là:

$$g_i = \omega_i \frac{\partial \ell(y_i, \hat{f}_i^{(t-1)})}{\partial \hat{f}_i^{(t-1)}} = \omega_i \left(\hat{p}_i^{(t-1)} - y_i\right), \qquad h_i = \omega_i \frac{\partial^2 \ell(y_i, \hat{f}_i^{(t-1)})}{\partial \left(\hat{f}_i^{(t-1)}\right)^2} = \omega_i \, \hat{p}_i^{(t-1)}\left(1 - \hat{p}_i^{(t-1)}\right) \tag{1.13}$$

Gọi $I_j = \{i \mid q(\mathbf{x}_i) = j\}$ là tập chỉ số các mẫu rơi vào nút lá $j$, đặt $G_j = \sum_{i \in I_j} g_i$ và $H_j = \sum_{i \in I_j} h_i$. Trong trường hợp xét điều chuẩn $L_2$ ($\lambda_1 = 0$, hoặc tổng quát hóa bằng toán tử ngưỡng mềm $\text{soft-threshold}$ khi $\lambda_1 > 0$), nghiệm tối ưu của giá trị nút lá $v_j^*$ và mức giảm hàm mục tiêu (*Split Gain*) khi tách một nút cha $I = I_L \cup I_R$ thành hai nút con trái – phải được xác định dưới dạng đóng:

$$v_j^* = -\frac{\mathcal{T}_{\lambda_1}(G_j)}{H_j + \lambda_2}, \qquad \text{Gain} = \frac{1}{2} \left[ \frac{\mathcal{T}_{\lambda_1}(G_L)^2}{H_L + \lambda_2} + \frac{\mathcal{T}_{\lambda_1}(G_R)^2}{H_R + \lambda_2} - \frac{\mathcal{T}_{\lambda_1}(G_L + G_R)^2}{H_L + H_R + \lambda_2} \right] - \gamma \tag{1.14}$$

trong đó $\mathcal{T}_{\lambda_1}(G) = \text{sign}(G)\max(|G| - \lambda_1, 0)$ là toán tử co ngưỡng chuẩn $L_1$.

#### b) Cơ chế tăng tốc và xử lý đặc thù dữ liệu bảng của LightGBM

Để mở rộng hiệu quả trên các tập dữ liệu hàng trăm nghìn dòng và hàng trăm cột đặc trưng như *Home Credit Default Risk*, LightGBM tích hợp bốn cơ chế cốt lõi [5]:
1. **Tìm điểm chia dựa trên biểu đồ tần suất (*Histogram-based Splitting*):** Thay vì sắp xếp toàn bộ giá trị thực liên tục tại mỗi nút với chi phí $\mathcal{O}(N \cdot d)$, LightGBM lượng tử hóa từng đặc trưng thành $K$ giỏ rời rạc (thường $K = 255$) trước khi huấn luyện và cộng dồn tổng $G, H$ trên từng giỏ, giảm độ phức tạp tìm ngưỡng chia xuống $\mathcal{O}(K \cdot d)$ và tiết kiệm đáng kể bộ nhớ.
2. **Phát triển cây theo lá (*Leaf-wise / Best-first Tree Growth*):** Khác với chiến lược mở rộng đồng loạt mọi nút cùng độ sâu (*Level-wise*), LightGBM luôn chọn tách nút lá hiện tại có $\text{Gain}$ lớn nhất trên toàn cây. Với cùng số lượng nút lá, chiến lược *Leaf-wise* giảm sai số huấn luyện nhanh hơn, nhưng dễ dẫn tới cây sâu lệch trên tập dữ liệu nhiễu nếu không kiểm soát đồng thời bằng giới hạn số lá tối đa (`num_leaves`), số mẫu tối thiểu tại một lá (`min_child_samples`) và lấy mẫu ngẫu nhiên hàng/cột (`bagging_fraction`, `feature_fraction`).
3. **GOSS và EFB:** *Gradient-based One-Side Sampling* (GOSS) giữ lại các mẫu có $|g_i|$ lớn (đang bị dự đoán sai nhiều) và lấy mẫu ngẫu nhiên có bù trọng số trên nhóm $|g_i|$ nhỏ để ước lượng nhanh độ lợi phân tách; trong khi *Exclusive Feature Bundling* (EFB) gộp các đặc trưng thưa loại trừ lẫn nhau (như các cột mã hóa one-hot) thành một bó đặc trưng duy nhất nhằm giảm số cột hiệu dụng.
4. **Xử lý tự nhiên giá trị khuyết thiếu (`NaN`):** Khi đánh giá một điểm chia trên đặc trưng có giá trị thiếu, LightGBM thử gán toàn bộ nhóm mẫu `NaN` sang nhánh trái hoặc nhánh phải và lưu lại hướng đi nào mang lại $\text{Gain}$ cao hơn làm nhánh mặc định. Nhờ vậy, thông tin "khách hàng không có lịch sử tín dụng tại một bảng phụ" có thể được cây khai thác trực tiếp mà không bắt buộc phải gán giá trị trung vị nhân tạo.

---

### 1.2.3. Mạng học sâu chú ý tuần tự TabNet

#### a) Kiến trúc quyết định đa bước (Sequential Multi-step Architecture)

TabNet [3] là kiến trúc mạng nơ-ron sâu được thiết kế riêng cho dữ liệu dạng bảng. Thay vì đưa toàn bộ vector đặc trưng qua các tầng kết nối đầy đủ (*MLP*) một lần duy nhất, TabNet xử lý đầu vào đã chuẩn hóa $\mathbf{x} \in \mathbb{R}^d$ (sau bước *Batch Normalization*) qua $N_{\text{steps}}$ bước quyết định tuần tự ($i = 1, 2, \dots, N_{\text{steps}}$). Ở mỗi bước thứ $i$, mạng sử dụng thông tin suy luận từ bước trước $i - 1$ để quyết định nên tập trung "chú ý" vào nhóm đặc trưng nào của riêng hồ sơ đó.

Hai khối thành phần chính trong mỗi bước quyết định gồm:
- **Feature Transformer:** Gồm chuỗi các tầng tuyến tính kết hợp chuẩn hóa theo lô (*Batch Normalization*) và hàm kích hoạt cổng tuyến tính **GLU** (*Gated Linear Unit*, trong đó đầu ra được tách đôi để một nửa đi qua hàm Sigmoid làm cổng điều tiết cho nửa còn lại), nối tắt phần dư với hệ số chuẩn hóa phương sai $\sqrt{0{,}5}$. Một phần các tầng trong *Feature Transformer* chia sẻ trọng số xuyên suốt mọi bước quyết định để tăng tính bền vững tham số, phần còn lại có trọng số riêng cho từng bước. Đầu ra của khối tại bước $i$ được tách thành hai vector: phần đóng góp quyết định $\mathbf{d}[i] \in \mathbb{R}^{n_d}$ và phần thông tin truyền sang bộ chú ý bước kế tiếp $\mathbf{a}[i] \in \mathbb{R}^{n_a}$:

  $$[\mathbf{d}[i], \, \mathbf{a}[i]] = f_i\left(\mathbf{M}[i] \odot \mathbf{x}\right) \tag{1.15}$$

  với $\odot$ là phép nhân từng phần tử (*Hadamard product*) và $\mathbf{M}[i] \in [0, 1]^d$ là mặt nạ chọn đặc trưng tại bước $i$.

- **Attentive Transformer và mặt nạ thưa Sparsemax:** Mặt nạ chú ý $\mathbf{M}[i]$ được sinh động theo từng mẫu đầu vào (*instance-wise feature selection*) từ vector ngữ cảnh bước trước $\mathbf{a}[i-1]$:

  $$\mathbf{M}[i] = \text{sparsemax}\left(\mathbf{P}[i-1] \odot h_i(\mathbf{a}[i-1])\right) \tag{1.16}$$

  trong đó $h_i(\cdot)$ là một tầng tuyến tính kèm Batch Normalization; hàm chiếu $\text{sparsemax}(\mathbf{u}) = \arg\min_{\mathbf{q} \in \Delta^{d-1}} \|\mathbf{q} - \mathbf{u}\|_2^2$ chiếu vector điểm số lên đơn hình xác suất $\Delta^{d-1}$ ($\sum_{j=1}^d M_j[i] = 1, M_j[i] \ge 0$), khác với $\text{softmax}$ ở chỗ có khả năng gán giá trị $0$ tuyệt đối cho các đặc trưng không liên quan. Đại lượng $\mathbf{P}[i-1] \in \mathbb{R}^d$ là thang đo mức độ ưu tiên tiên nghiệm (*prior scale*) theo dõi mức độ một đặc trưng đã được khai thác ở các bước trước:

  $$\mathbf{P}[i] = \prod_{s=1}^{i} \left(\gamma - \mathbf{M}[s]\right), \qquad \mathbf{P}[0] = \mathbf{1}_d \tag{1.17}$$

  Siêu tham số thư giãn $\gamma \ge 1$ kiểm soát mức độ tái sử dụng đặc trưng: khi $\gamma \to 1$, một đặc trưng đã được chú ý mạnh ở bước trước sẽ bị giảm trọng số ở các bước sau; khi $\gamma > 1$, đặc trưng quan trọng được phép tham gia vào nhiều bước quyết định khác nhau.

#### b) Tổng hợp dự đoán và hàm mất mát điều chuẩn độ thưa

Sau $N_{\text{steps}}$ bước quyết định, các vector quyết định thành phần được đi qua hàm kích hoạt $\text{ReLU}$ và cộng gộp thành biểu diễn tổng thể $\mathbf{d}_{\text{out}}$, rồi chiếu tuyến tính sang logit dự đoán xác suất vỡ nợ:

$$\mathbf{d}_{\text{out}} = \sum_{i=1}^{N_{\text{steps}}} \text{ReLU}\left(\mathbf{d}[i]\right), \qquad \hat{p} = \sigma\left(\mathbf{w}_{\text{out}}^\top \mathbf{d}_{\text{out}} + b_{\text{out}}\right) \tag{1.18}$$

Để khuyến khích mặt nạ $\mathbf{M}[i]$ chọn lọc gọn một số ít đặc trưng nổi bật tại mỗi bước, hàm mất mát huấn luyện của TabNet kết hợp hàm Binary Cross-Entropy $\mathcal{L}_{\text{BCE}}$ với số hạng điều chuẩn độ thưa dạng entropy $\mathcal{L}_{\text{sparse}}$ (hệ số $\lambda_{\text{sparse}} \ge 0$, hằng số nhỏ $\varepsilon > 0$ đảm bảo ổn định số học):

$$\mathcal{L}_{\text{TabNet}} = \mathcal{L}_{\text{BCE}}(y, \hat{p}) + \lambda_{\text{sparse}} \, \mathcal{L}_{\text{sparse}}, \qquad \mathcal{L}_{\text{sparse}} = -\frac{1}{N \cdot N_{\text{steps}}} \sum_{n=1}^N \sum_{i=1}^{N_{\text{steps}}} \sum_{j=1}^d M_{n,j}[i] \ln\left(M_{n,j}[i] + \varepsilon\right) \tag{1.19}$$

---

## 1.3. Các kỹ thuật tiền xử lý đặc thù và bộ độ đo đánh giá

### 1.3.1. Các kỹ thuật tiền xử lý và hiệu chỉnh xác suất đặc thù

#### a) Xử lý ngoại lai và khuyết thiếu bảo toàn thông tin tín dụng

Dữ liệu hồ sơ vay thường đồng thời xuất hiện hai hiện tượng phi chuẩn:
- **Giá trị ngoại lai cực đoan và mã quy ước (*Outliers & Sentinel Codes*):** Các biến tỷ số tài chính (như tỷ lệ nợ trên thu nhập hoặc mức sử dụng thẻ khi mẫu số tiệm cận $0$) dễ phát sinh đuôi phân phối rất dài, bên cạnh các mã số đặc biệt dùng để đánh dấu trạng thái không áp dụng. Kỹ thuật **cắt ngưỡng theo phân vị** (*Winsorization / Percentile Clipping*) giới hạn biến $x_j$ vào đoạn $[q_{\text{low}}, q_{\text{high}}]$ được ước lượng chỉ trên tập huấn luyện, giúp ổn định thang đo cho mô hình tuyến tính và mạng nơ-ron mà không loại bỏ bản ghi.
- **Khuyết thiếu mang thông tin (*Informative Missingness*):** Trong thẩm định tín dụng, việc thiếu thu nhập xác minh hoặc thiếu điểm tham chiếu từ trung tâm tín dụng thường không xảy ra hoàn toàn ngẫu nhiên (*Missing Not At Random* — MNAR) mà gắn liền với nhóm khách hàng lao động tự do hoặc mỏng lịch sử tín dụng (*thin-file*). Vì vậy, đối với các mô hình yêu cầu ma trận đầu vào đầy đủ (`numeric`), việc điền khuyết bằng trung vị tập huấn luyện cần đi kèm các cột cờ nhị phân chỉ báo thiếu $\mathbb{I}(x_{ij} \text{ là NaN}) \in \{0, 1\}$ để mô hình không đánh mất tín hiệu rủi ro từ bản thân trạng thái khuyết.

#### b) Phân giỏ (Binning), Weight of Evidence (WoE) và Information Value (IV)

Xét một đặc trưng $X$ được chia thành $K$ giỏ rời nhau $B_1, B_2, \dots, B_K$ trên tập huấn luyện (bao gồm một giỏ riêng cho giá trị thiếu nếu tồn tại). Gọi $N_{0,k}$ và $N_{1,k}$ lần lượt là số lượng hồ sơ Tốt ($y = 0$) và Xấu ($y = 1$) rơi vào giỏ thứ $k$, với tổng số hồ sơ hai lớp trên tập huấn luyện là $N_0 = \sum_{k=1}^K N_{0,k}$ và $N_1 = \sum_{k=1}^K N_{1,k}$. Để tránh suy biến logarit khi một giỏ có số quan sát của một lớp bằng $0$, tỷ trọng phân phối của từng lớp trong giỏ thứ $k$ được làm trơn Laplace với tham số $\alpha > 0$ (thông thường $\alpha = 0{,}5$):

$$\tilde{p}_{0,k} = \frac{N_{0,k} + \alpha}{N_0 + \alpha K'}, \qquad \tilde{p}_{1,k} = \frac{N_{1,k} + \alpha}{N_1 + \alpha K'} \tag{1.20}$$

với $K'$ là số giỏ thực tế có quan sát trên tập huấn luyện. Khi đó, **Trọng số bằng chứng** (*Weight of Evidence* — $\text{WoE}_k$) của giỏ thứ $k$ và **Giá trị thông tin** (*Information Value* — $\text{IV}$) của toàn bộ đặc trưng $X$ được xác định bởi [8]:

$$\text{WoE}_k = \ln\left(\frac{\tilde{p}_{0,k}}{\tilde{p}_{1,k}}\right), \qquad \text{IV}(X) = \sum_{k=1}^K \left(\tilde{p}_{0,k} - \tilde{p}_{1,k}\right) \cdot \text{WoE}_k \tag{1.21}$$

Về bản chất lý thuyết thông tin, $\text{IV}(X)$ chính là phân kỳ Kullback-Leibler đối xứng (phân kỳ Jeffreys) đo độ tách biệt giữa hai phân phối rời rạc $P(X \mid y = 0)$ và $P(X \mid y = 1)$, do đó luôn không âm ($\text{IV}(X) \ge 0$). Trong quá trình phân giỏ cho biến liên tục, các điểm chia phân vị ban đầu có thể được gộp lặp (*bin merging*) nhằm đảm bảo mỗi giỏ đạt tỷ trọng mẫu tối thiểu và dãy giá trị $\text{WoE}_k$ biến thiên **đơn điệu** theo chiều giá trị của đặc trưng. Sức mạnh dự báo đơn biến của một đặc trưng trong chấm điểm tín dụng thường được tham chiếu theo thang quy ước thực nghiệm của Siddiqi [8] trình bày tại Bảng 1.1.

**Bảng 1.1.** Ngưỡng tham chiếu đánh giá sức mạnh dự báo của đặc trưng theo chỉ số IV (theo Siddiqi [8])

| Khoảng giá trị $\text{IV}$ | Mức độ dự báo rủi ro đơn biến | Hàm ý trong chọn lọc đặc trưng |
|---|---|---|
| $\text{IV} < 0{,}02$ | Hầu như không có khả năng dự báo | Thường loại bỏ khỏi mô hình Scorecard |
| $0{,}02 \le \text{IV} < 0{,}10$ | Sức mạnh dự báo yếu | Cân nhắc giữ lại nếu bổ sung thông tin độc lập |
| $0{,}10 \le \text{IV} < 0{,}30$ | Sức mạnh dự báo trung bình | Nhóm đặc trưng đóng góp tốt cho bảng điểm |
| $0{,}30 \le \text{IV} \le 0{,}50$ | Sức mạnh dự báo mạnh | Nhóm đặc trưng trụ cột của mô hình |
| $\text{IV} > 0{,}50$ | Cao bất thường, cần rà soát kỹ | Kiểm tra nguy cơ rò rỉ nhãn (*target leakage*) trước khi sử dụng |

> **Lưu ý về nguy cơ rò rỉ dữ liệu qua phép biến đổi WoE:** Vì Công thức (1.20)–(1.21) sử dụng trực tiếp nhãn mục tiêu $y$ để ước lượng $\text{WoE}_k$ và $\text{IV}$, nếu tính bảng WoE một lần trên toàn bộ dữ liệu (hoặc toàn bộ tập *Train*) trước khi chia fold kiểm định chéo, thông tin nhãn của fold kiểm định đã đi vào giá trị đặc trưng của chính fold đó. Do đó, mọi bước xác định ranh giới giỏ, tính WoE và lọc biến theo IV bắt buộc phải thực hiện **độc lập bên trong từng fold huấn luyện** (*Fold-safe WoE Encoding*).

#### c) Cân bằng trọng số lớp và hiệu chỉnh xác suất dự báo

Khi huấn luyện mô hình với trọng số cân bằng lớp trên tập *Train* (gán trọng số trung bình $\omega_1$ cho lớp vỡ nợ và $\omega_0$ cho lớp không vỡ nợ sao cho tổng trọng số hai lớp xấp xỉ nhau, tức $\frac{\omega_1}{\omega_0} \approx \frac{N_0}{N_1} \gg 1$), thứ tự xếp hạng rủi ro được bảo toàn hoặc cải thiện cho lớp thiểu số, nhưng xác suất đầu ra thô $\tilde{p}(\mathbf{x}) = \sigma(f(\mathbf{x}))$ sẽ bị đẩy vọt lên quanh mốc $0{,}5$ theo phân phối đã cân bằng nhân tạo thay vì phản ánh xác suất vỡ nợ thực của quần thể.

Theo định lý Bayes về sự thay đổi xác suất tiên nghiệm khi trọng số lớp thay đổi với nhân tử $\omega_1 / \omega_0$, biên log-odds tối ưu trên phân phối có trọng số bị dịch đi một hằng số cộng $\Delta = \ln(\omega_1 / \omega_0)$ so với log-odds trên phân phối gốc. Vì vậy, bước **hiệu chỉnh độ lệch log-odds tiên nghiệm** (*Prior Log-Odds Shift*) khôi phục xác suất dự đoán trên phân phối gốc bằng biến đổi giải tích:

$$\hat{p}_{\text{prior}}(\mathbf{x}) = \sigma\left(f(\mathbf{x}) - \ln\frac{\omega_1}{\omega_0}\right) \tag{1.22}$$

Bên cạnh phép khử độ lệch tiên nghiệm giải tích, các mô hình cây tăng cường hoặc mô hình tuyến tính có điều chuẩn mạnh vẫn có thể chịu biến dạng đường cong xác suất (ví dụ hiện tượng đẩy xác suất về xa hoặc gần hai biên $0$ và $1$). Để tinh chỉnh đầu ra thành xác suất vỡ nợ đã hiệu chỉnh (*calibrated PD*), hai phương pháp hậu hiệu chỉnh (*Post-hoc Calibration*) được khớp trên một tập kiểm định độc lập với tập huấn luyện mô hình gốc:
1. **Hiệu chỉnh Sigmoid / Platt Scaling [7]:** Khớp một mô hình hồi quy Logistic một biến trên logit của xác suất dự đoán thô $s_i = \ln\frac{\tilde{p}_i}{1 - \tilde{p}_i}$:

   $$\hat{p}_{\text{Platt}, i} = \frac{1}{1 + \exp\left(-(a \, s_i + c)\right)}, \qquad (a, c) \in \mathbb{R}^2 \tag{1.23}$$

   Phương pháp này chỉ gồm hai tham số tự do nên rất ít nguy cơ quá khớp và bảo toàn nghiêm ngặt tính đơn điệu thứ bậc khi $a > 0$.
2. **Hồi quy đơn điệu phi tham số (*Isotonic Regression*):** Tìm hàm bậc thang không giảm $g: [0, 1] \to [0, 1]$ cực tiểu hóa tổng bình phương sai số $\sum_i (y_i - g(\tilde{p}_i))^2$ bằng thuật toán *Pool Adjacent Violators Algorithm* (PAVA). Isotonic Regression linh hoạt hơn khi độ lệch xác suất không mang dạng đường cong chữ S đối xứng, nhưng cần kiểm định chéo trên tập đủ lớn để tránh hiện tượng bậc thang quá khớp cục bộ.

---

### 1.3.2. Bộ độ đo đánh giá mô hình và công cụ giải thích

#### a) Hạn chế của độ chính xác tổng thể (Accuracy) trên dữ liệu mất cân bằng

Với tập dữ liệu mà tỷ lệ khách hàng vỡ nợ $\pi = P(y = 1)$ chỉ chiếm dưới $10\%$, một bộ phân loại tầm thường luôn dự đoán mọi khách hàng đều trả nợ tốt ($\hat{y}_i = 0, \forall i$) vẫn đạt độ chính xác tổng thể $\text{Accuracy} = 1 - \pi > 90\%$, trong khi hoàn toàn thất bại trong nhiệm vụ phát hiện rủi ro ($\text{Recall} = 0$). Do đó, báo cáo không sử dụng $\text{Accuracy}$ làm tiêu chí đánh giá hay lựa chọn mô hình, mà sử dụng tổ hợp các nhóm độ đo chuyên biệt dưới đây.

#### b) Nhóm độ đo phân tách và xếp hạng rủi ro (không phụ thuộc ngưỡng cắt)

Với một ngưỡng cắt bất kỳ $\tau \in [0, 1]$, gọi **Tỷ lệ dương tính thật** (*True Positive Rate* / *Recall*) là $\text{TPR}(\tau) = P(\hat{p} \ge \tau \mid y = 1)$, **Tỷ lệ dương tính giả** (*False Positive Rate*) là $\text{FPR}(\tau) = P(\hat{p} \ge \tau \mid y = 0)$ và **Độ chuẩn xác** (*Precision*) là $\text{Prec}(\tau) = P(y = 1 \mid \hat{p} \ge \tau)$.

- **ROC-AUC và Hệ số Gini:** Đường cong ROC biểu diễn quỹ tích $(\text{FPR}(\tau), \text{TPR}(\tau))$ khi quét $\tau$ từ $1$ về $0$. Diện tích dưới đường cong **ROC-AUC** có ý nghĩa xác suất là khả năng mô hình chấm xác suất rủi ro cho một hồ sơ vỡ nợ ngẫu nhiên cao hơn một hồ sơ không vỡ nợ ngẫu nhiên:

  $$\text{ROC-AUC} = \int_0^1 \text{TPR}\left(\text{FPR}^{-1}(u)\right) du = P\left(\hat{p}_i > \hat{p}_j \mid y_i = 1, y_j = 0\right) + \frac{1}{2}P\left(\hat{p}_i = \hat{p}_j \mid y_i = 1, y_j = 0\right) \tag{1.24}$$

  Trong ngành tài chính – ngân hàng, năng lực phân tách thường được quy đổi tương đương sang **Hệ số Gini** (hay *Accuracy Ratio*), nhận giá trị từ $0$ (phân loại ngẫu nhiên) đến $1$ (phân tách hoàn hảo) [8]:

  $$\text{Gini} = 2 \times \text{ROC-AUC} - 1 \tag{1.25}$$

- **Thống kê Kolmogorov-Smirnov (KS):** Đo khoảng cách thẳng đứng cực đại giữa hàm phân phối tích lũy thực nghiệm của xác suất dự đoán trên hai nhóm Tốt và Xấu — tương đương hiệu số cực đại giữa $\text{TPR}$ và $\text{FPR}$ trên mọi ngưỡng $\tau$:

  $$\text{KS} = \max_{\tau \in [0, 1]} \left| \text{TPR}(\tau) - \text{FPR}(\tau) \right| \tag{1.26}$$

  Chỉ số $\text{KS} \in [0, 1]$ phản ánh trực tiếp khả năng tách đôi hai quần thể khách hàng tại vùng ngưỡng phân chia tốt nhất.

- **PR-AUC (*Average Precision*):** Đường cong Precision-Recall biểu diễn quan hệ giữa $\text{Prec}(\tau)$ và $\text{TPR}(\tau)$, có đường cơ sở ngẫu nhiên bằng đúng tỷ lệ lớp dương $\pi$. Khi số lượng mẫu âm $N_0 \gg N_1$, một sự gia tăng lớn về số ca báo động giả ($\text{FP}$) có thể chỉ làm $\text{FPR} = \text{FP}/N_0$ nhích lên rất ít trên đường ROC nhưng lại làm $\text{Precision} = \text{TP}/(\text{TP} + \text{FP})$ sụt giảm mạnh. Vì vậy, diện tích dưới đường cong Precision-Recall (xấp xỉ không nội suy tuyến tính qua **Average Precision**):

  $$\text{AP} = \sum_{k} \left(R_k - R_{k-1}\right) P_k \tag{1.27}$$

  (với $P_k, R_k$ là Precision và Recall tại ngưỡng xếp hạng thứ $k$) là thước đo nhạy bén nhất để phân biệt chất lượng phát hiện nhóm hồ sơ vỡ nợ thiểu số.

#### c) Nhóm độ đo chất lượng xác suất (Calibration Metrics)

Để đánh giá mức độ khớp giữa xác suất vỡ nợ dự đoán $\hat{p}_i$ và nhãn thực tế $y_i \in \{0, 1\}$, hai hàm sai số xác suất chuẩn xác thực sự (*Strictly Proper Scoring Rules*) được sử dụng đồng thời là **Log Loss** và **Brier Score**:

$$\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i) \right], \qquad \text{Brier} = \frac{1}{N} \sum_{i=1}^N \left(\hat{p}_i - y_i\right)^2 \tag{1.28}$$

Giá trị $\text{LogLoss}$ và $\text{Brier}$ càng nhỏ chứng tỏ xác suất dự báo càng chính xác và ít lệch hiệu chỉnh; trong đó Log Loss phạt rất nặng các dự đoán sai nhưng quá tự tin ($\hat{p}_i \approx 0$ khi $y_i = 1$), còn Brier Score đo sai số toàn phương trung bình trên thang xác suất và được kiểm tra trực quan kèm **Đường cong độ tin cậy** (*Reliability Curve* — đối chiếu xác suất dự đoán trung bình với tỷ lệ vỡ nợ thực tế trong từng phân vị dự báo, so với đường chéo lý tưởng $45^\circ$).

#### d) Nhóm độ đo phân loại tại ngưỡng cắt và hàm chi phí bất đối xứng

Khi áp dụng một ngưỡng quyết định cụ thể $\tau \in [0, 1]$ để gán nhãn $\hat{y}_i = \mathbb{I}(\hat{p}_i \ge \tau)$ (trong đó $\hat{y}_i = 1$ tương ứng cảnh báo rủi ro cao / từ chối cấp vay mô phỏng, và $\hat{y}_i = 0$ tương ứng chấp thuận hồ sơ), kết quả phân loại trên $N$ mẫu được tóm tắt bởi **Ma trận nhầm lẫn** (*Confusion Matrix*) gồm bốn thành phần:
- $\text{TP}$ (*True Positive*): số hồ sơ vỡ nợ được nhận diện đúng ($\hat{y} = 1, y = 1$).
- $\text{TN}$ (*True Negative*): số hồ sơ trả nợ tốt được nhận diện đúng ($\hat{y} = 0, y = 0$).
- $\text{FP}$ (*False Positive* — Sai lầm loại I): số hồ sơ trả nợ tốt bị gán nhầm vào nhóm rủi ro cao ($\hat{y} = 1, y = 0$), gây ra **chi phí cơ hội** do từ chối nhầm khách hàng tiềm năng.
- $\text{FN}$ (*False Negative* — Sai lầm loại II): số hồ sơ vỡ nợ bị bỏ lọt vào nhóm an toàn ($\hat{y} = 0, y = 1$), gây ra **tổn thất tín dụng trực tiếp** do giải ngân cho khoản vay mất khả năng thu hồi.

Từ ma trận nhầm lẫn, ba chỉ số phân loại tại ngưỡng $\tau$ được xác định bởi:

$$\text{Precision}(\tau) = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall}(\tau) = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1(\tau) = \frac{2 \cdot \text{Precision}(\tau) \cdot \text{Recall}(\tau)}{\text{Precision}(\tau) + \text{Recall}(\tau)} \tag{1.29}$$

Vì tổn thất của một ca $\text{FN}$ trong tín dụng lớn hơn đáng kể so với chi phí cơ hội của một ca $\text{FP}$ ($C_{\text{FN}} > C_{\text{FP}} > 0$), việc sử dụng ngưỡng mặc định $\tau = 0{,}5$ sẽ thiên vị nặng cho lớp đa số ($y = 0$) và khiến $\text{Recall}$ rất thấp. Theo lý thuyết quyết định Bayes tối thiểu hóa rủi ro, nếu xác suất $\hat{p}$ đã được hiệu chỉnh tốt, ngưỡng lý thuyết tối ưu xấp xỉ $\tau_{\text{Bayes}} = \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}}$ (chẳng hạn với tỷ lệ chi phí $C_{\text{FN}} : C_{\text{FP}} = 5 : 1$, ngưỡng lý thuyết rơi vào khoảng $1 / 6 \approx 0{,}167$). Trong thực nghiệm, để tính đến sai số hiệu chỉnh hữu hạn trên dữ liệu thực, ngưỡng quyết định $\tau^*$ được chọn bằng cách cực tiểu hóa trực tiếp **chi phí sai lầm trung bình trên mỗi hồ sơ** trên tập kiểm định (*Validation*):

$$\bar{C}(\tau) = \frac{C_{\text{FN}} \cdot \text{FN}(\tau) + C_{\text{FP}} \cdot \text{FP}(\tau)}{N}, \qquad \tau^* = \arg\min_{\tau \in [0, 1]} \bar{C}_{\text{val}}(\tau) \tag{1.30}$$

sau đó cố định $\tau^*$ để đánh giá khách quan một lần trên tập kiểm thử (*Test*).

#### e) Độ đo ổn định phân phối (PSI / CSI) và giải thích mô hình với SHAP

- **Chỉ số ổn định quần thể (*Population Stability Index* — PSI và *Characteristic Stability Index* — CSI):** Để kiểm tra xem phân phối điểm số dự báo (PSI) hoặc phân phối của từng đặc trưng đầu vào (CSI) có bị trôi dạt giữa tập tham chiếu (tập *Train*) và tập đối chiếu (tập *Validation* / *Test* / *Competition*) hay không, dữ liệu được chia thành $B$ giỏ theo phân vị của tập tham chiếu. Gọi $r_b$ và $a_b$ lần lượt là tỷ trọng mẫu rơi vào giỏ $b$ trên tập tham chiếu và tập thực tế, chỉ số ổn định được tính bởi [8]:

  $$\text{PSI} = \sum_{b=1}^B \left(a_b - r_b\right) \ln\left(\frac{a_b}{r_b}\right) \tag{1.31}$$

  Theo quy ước thẩm định mô hình tín dụng của Siddiqi [8], $\text{PSI} < 0{,}10$ cho thấy phân phối ổn định không có dịch chuyển đáng kể; $0{,}10 \le \text{PSI} < 0{,}25$ cảnh báo biến động nhẹ cần theo dõi; và $\text{PSI} \ge 0{,}25$ báo hiệu sự dịch chuyển phân phối nghiêm trọng.

- **Giải thích dự đoán bằng giá trị Shapley (SHAP / TreeSHAP):** Dựa trên lý thuyết trò chơi hợp tác, phương pháp **SHAP** (*SHapley Additive exPlanations*) [6] biểu diễn đầu ra biên log-odds $f(\mathbf{x})$ của mô hình trên một hồ sơ cụ thể dưới dạng mô hình cộng tính cục bộ của các giá trị đóng góp $\phi_j(\mathbf{x}) \in \mathbb{R}$:

  $$f(\mathbf{x}) = \phi_0 + \sum_{j=1}^d \phi_j(\mathbf{x}) \tag{1.32}$$

  trong đó $\phi_0 = \mathbb{E}[f(\mathbf{X})]$ là giá trị log-odds cơ sở trung bình, còn giá trị Shapley $\phi_j(\mathbf{x})$ là mức đóng góp biên trung bình của đặc trưng thứ $j$ trên mọi tập con liên minh $S \subseteq \{1, \dots, d\} \setminus \{j\}$:

  $$\phi_j(\mathbf{x}) = \sum_{S \subseteq \{1, \dots, d\} \setminus \{j\}} \frac{|S|!\,(d - |S| - 1)!}{d!} \left[ f_{S \cup \{j\}}(\mathbf{x}_{S \cup \{j\}}) - f_S(\mathbf{x}_S) \right] \tag{1.33}$$

  Đối với mô hình cây như LightGBM, thuật toán **TreeSHAP** tính chính xác nghiệm của Công thức (1.33) trong thời gian đa thức theo cấu trúc cây thay vì độ phức tạp hàm mũ $\mathcal{O}(2^d)$. Giá trị $\phi_j(\mathbf{x}) > 0$ cho biết đặc trưng thứ $j$ của hồ sơ đang đẩy log-odds vỡ nợ tăng lên so với mức cơ sở, ngược lại $\phi_j(\mathbf{x}) < 0$ cho biết đặc trưng đó giúp kéo giảm mức độ rủi ro dự đoán. Cần nhấn mạnh hai giới hạn phương pháp luận khi diễn giải kết quả: thứ nhất, giá trị SHAP phân rã cộng tính trên không gian **log-odds gốc** $f(\mathbf{x})$ chứ không cộng tính tuyến tính trực tiếp trên xác suất sau bước biến đổi phi tuyến Platt Scaling; thứ hai, SHAP chỉ mô tả cách mô hình sử dụng mối liên hệ thống kê trong dữ liệu huấn luyện để đưa ra dự đoán, hoàn toàn **không phải bằng chứng về quan hệ nhân quả** hay kết luận pháp lý về tính công bằng tín dụng.

<div style="page-break-after: always;"></div>

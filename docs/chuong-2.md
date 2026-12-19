# CHƯƠNG 2: PHÂN TÍCH VÀ TIỀN XỬ LÝ DỮ LIỆU

Chương này trình bày chi tiết đặc điểm của hai bộ dữ liệu thực nghiệm, các phát hiện trọng tâm từ quá trình phân tích khám phá dữ liệu (*Exploratory Data Analysis* — EDA) và toàn bộ quy trình làm sạch, kiến tạo đặc trưng cũng như phân chia dữ liệu chống rò rỉ. Mọi thống kê kiểm kê quy mô gốc, tỷ lệ khuyết thiếu, giá trị dị biệt và kích thước không gian đặc trưng sau biến đổi đều được trích xuất trực tiếp từ chuỗi thực nghiệm tại các notebook `01_EDA.ipynb`, `02a_GiveMeSomeCredit_Preprocessing.ipynb`, `02b_HomeCredit_Preprocessing.ipynb` và `02c_HomeCredit_Application_Only.ipynb`.

---

## 2.1. Mô tả nguồn dữ liệu, kích thước, thuộc tính và biến mục tiêu

Thực nghiệm của đề tài được đặt trên hai bộ dữ liệu rủi ro tín dụng tiêu dùng quy mô lớn công bố qua nền tảng Kaggle [10, 11]. Hai bộ dữ liệu đại diện cho hai bối cảnh dữ liệu tín dụng rất khác nhau trong thực tế: một bộ dữ liệu bảng đơn gọn nhẹ giàu tín hiệu hành vi quá hạn gần nhất (*Give Me Some Credit*) và một hệ cơ sở dữ liệu quan hệ đa bảng phức tạp với tỷ lệ khuyết thiếu cao hướng tới phân khúc khách hàng mỏng lịch sử ngân hàng (*Home Credit Default Risk*).

### 2.1.1. Bộ dữ liệu Give Me Some Credit

Bộ dữ liệu *Give Me Some Credit* [10] cung cấp thông tin tài chính và lịch sử trả nợ cá nhân của người vay tiêu dùng, bao gồm hai tệp dữ liệu nguồn:
- Tệp huấn luyện có nhãn (`cs-training.csv`): gồm **$150.000$ hồ sơ**, mỗi hồ sơ có $1$ cột chỉ số định danh dòng (`row_id`), **$10$ thuộc tính đặc trưng gốc** kiểu số và $1$ cột biến mục tiêu `SeriousDlqin2yrs`.
- Tệp kiểm thử cuộc thi (`cs-test.csv`): gồm **$101.503$ hồ sơ** cùng cấu trúc $10$ thuộc tính gốc nhưng cột `SeriousDlqin2yrs` để trống hoàn toàn (không công bố nhãn thật).

Biến mục tiêu nhị phân `SeriousDlqin2yrs` nhận giá trị $1$ nếu khách hàng phát sinh tình trạng **quá hạn thanh toán từ $90$ ngày trở lên** (hoặc rơi vào trạng thái nợ xấu nghiêm trọng tương đương) trong vòng $2$ năm tiếp theo kể từ thời điểm quan sát, và nhận giá trị $0$ trong trường hợp ngược lại. Trên toàn bộ $150.000$ hồ sơ có nhãn, có **$10.026$ hồ sơ** thuộc lớp dương ($y = 1$), chiếm tỷ lệ **$6{,}6840\%$**, phản ánh mức mất cân bằng lớp điển hình của danh mục tín dụng bán lẻ. Mười thuộc tính gốc của bộ dữ liệu được hệ thống hóa theo bốn nhóm ý nghĩa nghiệp vụ tại Bảng 2.1.

**Bảng 2.1.** Mô tả $10$ thuộc tính gốc và biến mục tiêu của bộ dữ liệu *Give Me Some Credit*

| Nhóm nghiệp vụ | Tên trường dữ liệu | Kiểu dữ liệu gốc | Ý nghĩa nghiệp vụ |
|---|---|---|---|
| **Biến mục tiêu** | `SeriousDlqin2yrs` | Nhị phân $\{0, 1\}$ | Quá hạn $\ge 90$ ngày trong vòng $2$ năm tiếp theo ($1$: có, $0$: không) |
| **Mức sử dụng hạn mức & Gánh nặng nợ** | `RevolvingUtilizationOfUnsecuredLines` | Số thực | Tổng số dư trên thẻ tín dụng và hạn mức tín chấp cá nhân chia cho tổng hạn mức được cấp |
| | `DebtRatio` | Số thực | Chi phí trả nợ hàng tháng, cấp dưỡng và sinh hoạt phí chia cho tổng thu nhập gộp hàng tháng |
| **Thu nhập & Nhân khẩu học** | `MonthlyIncome` | Số thực | Thu nhập hàng tháng của người vay |
| | `age` | Số nguyên | Tuổi của người vay (tính theo năm) |
| | `NumberOfDependents` | Số thực (đếm) | Số người phụ thuộc trong gia đình (không tính bản thân người vay) |
| **Quy mô khoản vay đang mở** | `NumberOfOpenCreditLinesAndLoans` | Số nguyên | Tổng số khoản vay trả góp (ô tô, tiêu dùng...) và hạn mức thẻ tín dụng đang mở |
| | `NumberRealEstateLoansOrLines` | Số nguyên | Số khoản vay thế chấp bất động sản và hạn mức tín dụng nhà ở |
| **Lịch sử quá hạn thanh toán ($2$ năm qua)** | `NumberOfTime30-59DaysPastDueNotWorse` | Số nguyên | Số lần khách hàng trả chậm từ $30$ đến $59$ ngày (nhưng không tệ hơn) trong $2$ năm qua |
| | `NumberOfTime60-89DaysPastDueNotWorse` | Số nguyên | Số lần khách hàng trả chậm từ $60$ đến $89$ ngày (nhưng không tệ hơn) trong $2$ năm qua |
| | `NumberOfTimes90DaysLate` | Số nguyên | Số lần khách hàng đã từng quá hạn từ $90$ ngày trở lên |

### 2.1.2. Bộ dữ liệu Home Credit Default Risk

Bộ dữ liệu *Home Credit Default Risk* do tập đoàn tài chính tiêu dùng Home Credit công bố [11] tập trung vào bài toán mở rộng khả năng tiếp cận tín dụng an toàn cho nhóm khách hàng có ít hoặc không có lịch sử giao dịch ngân hàng truyền thống. Khác với cấu trúc một bảng phẳng của *Give Me Some Credit*, dữ liệu của *Home Credit* được tổ chức thành một hệ thống gồm **$7$ bảng quan hệ** (tổng cộng hơn $58{,}48$ triệu bản ghi trên toàn bộ các tệp nguồn), xoay quanh bảng hồ sơ đăng ký vay hiện tại:

- **Bảng hồ sơ chính có nhãn (`application_train.csv`):** gồm **$307.511$ hồ sơ vay** và $122$ cột, trong đó `SK_ID_CURR` là khóa chính định danh khoản vay hiện tại, `TARGET` là nhãn mục tiêu nhị phân, và **$120$ thuộc tính đặc trưng gốc** (bao gồm cả biến số liên tục, biến đếm rời rạc và biến phân loại định danh) mô tả thông tin khoản vay (`AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`), thu nhập và nhân khẩu học (`AMT_INCOME_TOTAL`, `CODE_GENDER`, `DAYS_BIRTH`, `DAYS_EMPLOYED`, học vấn, nghề nghiệp, tình trạng gia đình), chỉ số đánh giá khu vực cư trú, $3$ điểm chuẩn hóa từ nguồn dữ liệu bên ngoài (`EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`) cùng hàng chục thuộc tính mô tả hiện trạng tòa nhà nơi khách hàng sinh sống. Tệp kiểm thử cuộc thi không công bố nhãn (`application_test.csv`) gồm **$48.744$ hồ sơ** và $121$ cột (thiếu cột `TARGET`).
- **Sáu bảng lịch sử tín dụng và hành vi thanh toán liên quan:** phản ánh lịch sử của cùng người vay tại các tổ chức tài chính khác (thông qua Trung tâm thông tin tín dụng — Credit Bureau) cũng như lịch sử các hợp đồng cũ tại chính Home Credit. Quy mô dòng, số cột và khóa liên kết của toàn bộ các bảng được tổng hợp tại Bảng 2.2, còn cấu trúc kết nối khóa `0..n` giữa các bảng được minh họa tại Hình 2.1.

**Bảng 2.2.** Kiểm kê quy mô và vai trò của các bảng dữ liệu trong *Home Credit Default Risk*

| Tên tệp dữ liệu | Số bản ghi (dòng) | Số cột | Khóa chính / Khóa nối | Nội dung thông tin phản ánh |
|---|---:|---:|---|---|
| `application_train.csv` | $307.511$ | $122$ | `SK_ID_CURR` | Hồ sơ đăng ký vay hiện tại (có nhãn `TARGET`) |
| `application_test.csv` | $48.744$ | $121$ | `SK_ID_CURR` | Hồ sơ đăng ký vay tập thi Kaggle (không công bố nhãn) |
| `bureau.csv` | $1.716.428$ | $17$ | `SK_ID_BUREAU` $\to$ `SK_ID_CURR` | Các khoản tín dụng trước đây của khách hàng tại tổ chức tài chính khác |
| `bureau_balance.csv` | $27.299.925$ | $3$ | `SK_ID_BUREAU` (nối gián tiếp) | Trạng thái trả nợ hàng tháng của từng khoản vay trong `bureau.csv` |
| `previous_application.csv` | $1.670.214$ | $37$ | `SK_ID_PREV` $\to$ `SK_ID_CURR` | Thông tin và kết quả xét duyệt các đơn xin vay trước đây tại Home Credit |
| `POS_CASH_balance.csv` | $10.001.358$ | $8$ | `SK_ID_PREV`, `SK_ID_CURR` | Lịch sử số dư và số ngày quá hạn hàng tháng của khoản vay mua hàng trả góp / tiền mặt cũ |
| `installments_payments.csv` | $13.605.401$ | $8$ | `SK_ID_PREV`, `SK_ID_CURR` | Lịch sử từng kỳ thanh toán thực tế so với lịch hẹn trả góp tại Home Credit |
| `credit_card_balance.csv` | $3.840.312$ | $23$ | `SK_ID_PREV`, `SK_ID_CURR` | Sao kê số dư, hạn mức thực tế và ngày trễ hạn hàng tháng của thẻ tín dụng cũ tại Home Credit |

![Sơ đồ quan hệ giữa bảng hồ sơ chính và 6 bảng lịch sử trong Home Credit Default Risk](../reports/eda/figures/hinh_3_1.png)

*Hình 2.1. Sơ đồ quan hệ khóa (`0..n`) giữa bảng hồ sơ vay hiện tại và 6 bảng lịch sử của bộ dữ liệu Home Credit Default Risk (trích xuất từ `reports/eda/figures/hinh_3_1.png`).*

Như thể hiện trên Hình 2.1, mối quan hệ từ bảng hồ sơ chính sang các bảng lịch sử là quan hệ một – nhiều tùy chọn (`0..n`): một khách hàng hiện tại có thể không có bất kỳ bản ghi lịch sử nào ở một bảng phụ, hoặc có hàng chục đến hàng trăm dòng lịch sử giao dịch theo tháng; riêng bảng `bureau_balance.csv` không chứa trực tiếp mã `SK_ID_CURR` mà phải liên kết bắc cầu qua khóa `SK_ID_BUREAU` của bảng `bureau.csv`.

Biến mục tiêu `TARGET` trong `application_train.csv` nhận giá trị $1$ đối với khách hàng **gặp khó khăn thanh toán** (trả chậm quá $X$ ngày trên ít nhất một trong $Y$ kỳ trả góp đầu tiên của khoản vay theo tiêu chí nội bộ của Home Credit) và bằng $0$ đối với các trường hợp trả nợ đúng hạn. Trong $307.511$ hồ sơ có nhãn, có **$24.825$ hồ sơ** mang nhãn `TARGET = 1`, tương ứng tỷ lệ lớp dương **$8{,}0729\%$**.

### 2.1.3. Đối chiếu tổng quan và nguyên tắc tách biệt hai bộ dữ liệu

Bảng 2.3 đặt hai bộ dữ liệu cạnh nhau để làm nổi bật sự bổ trợ về mặt kiểm chứng thực nghiệm. Dù cả hai cùng giải quyết bài toán dự đoán rủi ro vỡ nợ cá nhân, chúng khác biệt căn bản từ định nghĩa sự kiện vỡ nợ (`quá hạn >= 90 ngày trong 2 năm` so với `trễ hạn kỳ trả góp đầu`), thang đo tiền tệ, phân khúc khách hàng cho tới độ rộng và cấu trúc quan hệ của thuộc tính. Vì vậy, một nguyên tắc bắt buộc được duy trì xuyên suốt đề tài là **tiền xử lý, huấn luyện, hiệu chỉnh và đánh giá hoàn toàn độc lập trên từng bộ dữ liệu**, tuyệt đối không gộp chung bản ghi hay ánh xạ cưỡng bức các cột có tên gần giống nhau.

**Bảng 2.3.** Tổng hợp quy mô và đặc tính cấu trúc của hai bộ dữ liệu thực nghiệm

| Tiêu chí đối chiếu | Give Me Some Credit | Home Credit Default Risk |
|---|---|---|
| Số hồ sơ có nhãn | $150.000$ | $307.511$ |
| Số hồ sơ tập thi không công bố nhãn | $101.503$ | $48.744$ |
| Cấu trúc lưu trữ gốc | $1$ bảng phẳng duy nhất | $1$ bảng chính + $6$ bảng lịch sử quan hệ (`0..n`) |
| Số đặc trưng gốc tại bảng chính | $10$ (toàn bộ là biến số) | $120$ (hỗn hợp biến số và biến phân loại) |
| Biến mục tiêu | `SeriousDlqin2yrs` | `TARGET` |
| Số lượng hồ sơ lớp dương ($y = 1$) | $10.026$ | $24.825$ |
| Tỷ lệ lớp dương toàn tập có nhãn | $6{,}6840\%$ | $8{,}0729\%$ |

---

## 2.2. Phân tích khám phá dữ liệu (EDA)

Để tuân thủ chặt chẽ nguyên tắc chống rò rỉ dữ liệu ngay từ bước khảo sát, chỉ có bảng kiểm kê kích thước nguồn ở Mục 2.1 được đếm trên toàn bộ tệp gốc; toàn bộ các phân tích phân bố theo nhãn, thống kê tỷ lệ khuyết thiếu, phát hiện giá trị dị biệt và kiểm tra tương quan dưới đây đều được thực hiện **chỉ trên tập huấn luyện nội bộ (`Train`)** ($89.998$ hồ sơ đối với *Give Me Some Credit* và $184.506$ hồ sơ đối với *Home Credit Default Risk*, tái tạo khớp tuyệt đối theo danh sách khóa ID với bước chia tập ở Mục 2.3.1, `random_state = 42`), tuyệt đối không sử dụng thông tin từ tập *Validation* hay *Test* để định hướng tiền xử lý.

### 2.2.1. Phân tích mức độ mất cân bằng lớp

Hình 2.2 trực quan hóa quy mô tuyệt đối và tỷ trọng của hai lớp nhãn trên tập *Train* của cả hai bộ dữ liệu:
- Trên tập *Train* của *Give Me Some Credit* ($89.998$ hồ sơ), lớp trả nợ bình thường ($y = 0$) chiếm **$83.983$ hồ sơ** ($93{,}3165\%$), trong khi lớp quá hạn nghiêm trọng ($y = 1$) chỉ có **$6.015$ hồ sơ** ($6{,}6835\%$), tương ứng tỷ lệ mất cân bằng xấp xỉ **$13{,}96 : 1$**.
- Trên tập *Train* của *Home Credit Default Risk* ($184.506$ hồ sơ), lớp trả nợ bình thường ($y = 0$) gồm **$169.611$ hồ sơ** ($91{,}9271\%$) và lớp gặp khó khăn thanh toán ($y = 1$) gồm **$14.895$ hồ sơ** ($8{,}0729\%$), tương ứng tỷ lệ mất cân bằng xấp xỉ **$11{,}39 : 1$**.

![Phân bố số lượng và tỷ lệ hồ sơ lớp 0 và lớp 1 trên tập Train của hai bộ dữ liệu](../reports/eda/figures/hinh_3_2.png)

*Hình 2.2. So sánh số lượng và tỷ lệ hồ sơ lớp 0 (không vỡ nợ) và lớp 1 (vỡ nợ) trong tập Train của hai bộ dữ liệu (trích xuất từ `reports/eda/figures/hinh_3_2.png`).*

Sự chênh lệch hơn một bậc độ lớn giữa hai lớp xác nhận nhận định lý thuyết tại Chương 1: nếu tối ưu hóa mô hình không có cơ chế cân bằng trọng số hoặc chỉ cắt quyết định ở ngưỡng mặc định $\tau = 0{,}5$, bộ phân loại sẽ nghiêng mạnh về dự đoán lớp $0$ và bỏ sót phần lớn khách hàng rủi ro thực sự.

### 2.2.2. Phân tích dữ liệu khuyết thiếu và độ phủ lịch sử đa bảng

Khảo sát tình trạng khuyết thiếu (`NaN`) trên dữ liệu gốc của tập *Train* cho thấy quy mô và bản chất khuyết rất khác biệt giữa hai bộ dữ liệu (Bảng 2.4):

- **Trên Give Me Some Credit:** Trong tổng số $899.980$ ô đặc trưng gốc của tập *Train* ($89.998 \times 10$), có **$20.328$ ô bị khuyết** (chiếm $2{,}26\%$), tập trung duy nhất ở hai thuộc tính: `MonthlyIncome` thiếu **$17.944$ hồ sơ** (**$19{,}94\%$**) và `NumberOfDependents` thiếu **$2.384$ hồ sơ** (**$2{,}65\%$**); tám thuộc tính còn lại đầy đủ $100\%$. Đáng chú ý, nhóm hồ sơ khuyết `MonthlyIncome` trên tập *Train* có tỷ lệ vỡ nợ thực tế là **$5{,}44\%$**, thấp hơn mức **$6{,}99\%$** của nhóm có kê khai thu nhập. Sự khác biệt này chứng tỏ trạng thái "không ghi nhận thu nhập" không hoàn toàn ngẫu nhiên và cần được bảo toàn thông qua biến chỉ báo thiếu hoặc giỏ `Missing` riêng khi mã hóa WoE.
- **Trên Home Credit Default Risk:** Trong tổng số $22.140.720$ ô đặc trưng của bảng hồ sơ chính trên tập *Train* ($184.506 \times 120$), có tới **$5.482.226$ ô bị khuyết** (chiếm **$24{,}76\%$**). Như minh họa trên Hình 2.3, nhóm $12$ thuộc tính thiếu nhiều nhất (đứng đầu là `COMMONAREA_AVG` thiếu tới $128.797$ hồ sơ, tương ứng **$69{,}81\%$**) đều thuộc nhóm chỉ số kỹ thuật mô tả diện tích khu vực chung, tầng hầm, thang máy, lối vào của tòa nhà chung cư — vốn tự nhiên không tồn tại đối với khách hàng ở nhà riêng hoặc vùng nông thôn. Ngoài nhóm biến bất động sản, sự khuyết thiếu còn xuất hiện đậm nét ở các biến cốt lõi về nghề nghiệp và điểm tín dụng ngoại sinh: `EXT_SOURCE_1` thiếu **$56{,}29\%$** ($103.858$ hồ sơ), `OCCUPATION_TYPE` thiếu **$31{,}33\%$** ($57.810$ hồ sơ), `EXT_SOURCE_3` thiếu **$19{,}84\%$** ($36.598$ hồ sơ) và `EXT_SOURCE_2` thiếu **$0{,}21\%$** ($391$ hồ sơ). Riêng với `EXT_SOURCE_3`, tỷ lệ khuyết trong nhóm vỡ nợ (`TARGET = 1`) là **$22{,}80\%$** ($3.396 / 14.895$), cao hơn rõ rệt so với mức **$19{,}58\%$** ($33.202 / 169.611$) của nhóm trả nợ tốt (`TARGET = 0`), phản ánh thực tế rằng khách hàng chưa từng được chấm điểm tại hệ thống thông tin tín dụng bên ngoài tiềm ẩn rủi ro cao hơn.

**Bảng 2.4.** Thống kê các thuộc tính khuyết thiếu tiêu biểu trên tập *Train* của hai bộ dữ liệu

| Bộ dữ liệu | Tên thuộc tính | Số hồ sơ khuyết trên *Train* | Tỷ lệ khuyết trên *Train* (%) | Ghi chú nghiệp vụ |
|---|---|---:|---:|---|
| *Give Me Some Credit* | `MonthlyIncome` | $17.944$ | $19{,}94$ | Gắn liền với sự biến dạng của cột `DebtRatio` |
| *Give Me Some Credit* | `NumberOfDependents` | $2.384$ | $2{,}65$ | Biến đếm quy mô gia đình |
| *Home Credit* (bảng chính) | `COMMONAREA_AVG` | $128.797$ | $69{,}81$ | Đại diện cụm $>40$ biến kiến trúc tòa nhà thiếu ~50%–70% |
| *Home Credit* (bảng chính) | `EXT_SOURCE_1` | $103.858$ | $56{,}29$ | Điểm chấm ngoại sinh thứ nhất |
| *Home Credit* (bảng chính) | `OCCUPATION_TYPE` | $57.810$ | $31{,}33$ | Liên quan chặt đến nhóm không đi làm / hưu trí |
| *Home Credit* (bảng chính) | `EXT_SOURCE_3` | $36.598$ | $19{,}84$ | Tỷ lệ thiếu cao hơn ở lớp vỡ nợ ($22{,}80\%$ so với $19{,}58\%$) |
| *Home Credit* (bảng chính) | `EXT_SOURCE_2` | $391$ | $0{,}21$ | Điểm ngoại sinh có độ phủ đầy đủ nhất |

![Top 12 thuộc tính có tỷ lệ khuyết thiếu cao nhất trong bảng hồ sơ chính tập Train của Home Credit](../reports/eda/figures/hinh_3_4.png)

*Hình 2.3. Mười hai thuộc tính có tỷ lệ bản ghi khuyết thiếu cao nhất trong bảng `application_train.csv` trên tập Train của Home Credit Default Risk (trích xuất từ `reports/eda/figures/hinh_3_4.png`).*

Bên cạnh sự khuyết thiếu ngay trên bảng chính, việc kết nối sang $6$ bảng lịch sử của *Home Credit* (sau khi lọc đúng các sự kiện phát sinh trước thời điểm nộp hồ sơ vay hiện tại) cũng tạo ra các khoảng trống tự nhiên tùy theo lịch sử giao dịch của từng người vay. Bảng 2.5 thống kê tỷ lệ hồ sơ trong tập *Train* ($184.506$ khách hàng) thực sự có dữ liệu ở từng nguồn lịch sử. Có thể thấy gần $95\%$ khách hàng từng có hồ sơ đăng ký vay, hợp đồng mua trả góp và lịch sử trả góp cũ tại Home Credit, $85{,}72\%$ từng có khoản vay ghi nhận trên hệ thống `bureau.csv`, nhưng chỉ có **$29{,}40\%$** có chi tiết trạng thái tháng trong `bureau_balance.csv` và **$28{,}31\%$** từng sử dụng sản phẩm thẻ tín dụng (`credit_card_balance.csv`). Do đó, khi tổng hợp đặc trưng đa bảng sang cấp độ khách hàng `SK_ID_CURR`, tổng số ô khuyết của tập *Train* trên ma trận đặc trưng mở rộng tăng lên $6.861.544$ ô, đòi hỏi phải tách bạch rõ giữa trường hợp "số lần/số hợp đồng bằng $0$ do chưa từng sử dụng sản phẩm" với các biến tỷ số "không xác định (`NaN`) do mẫu số bằng $0$".

**Bảng 2.5.** Độ phủ dữ liệu của $6$ bảng lịch sử trên tập *Train* ($184.506$ hồ sơ) của *Home Credit Default Risk*

| Bảng dữ liệu lịch sử | Số khách hàng tập *Train* có bản ghi hợp lệ | Tỷ lệ hiện diện trên tập *Train* (%) |
|---|---:|---:|
| `installments_payments.csv` | $174.996$ | $94{,}85$ |
| `previous_application.csv` | $174.636$ | $94{,}65$ |
| `POS_CASH_balance.csv` | $173.672$ | $94{,}13$ |
| `bureau.csv` | $158.164$ | $85{,}72$ |
| `bureau_balance.csv` | $54.242$ | $29{,}40$ |
| `credit_card_balance.csv` | $52.231$ | $28{,}31$ |

### 2.2.3. Phân tích giá trị ngoại lai và mã quy ước đặc biệt

Kiểm tra miền giá trị vật lý và phân vị cực trị phát hiện nhiều giá trị bất thường mang bản chất rất khác nhau, nếu đưa thẳng vào mô hình tuyến tính hoặc mạng nơ-ron sẽ gây sai lệch nghiêm trọng:

1. **Mã quy ước `96` và `98` trong các biến đếm trễ hạn của *Give Me Some Credit*:** Trong ba cột `NumberOfTime30-59DaysPastDueNotWorse`, `60-89DaysPastDueNotWorse` và `90DaysLate`, bên cạnh các số đếm thực tế nhỏ ($0, 1, 2, \dots$), dữ liệu xuất hiện hai giá trị nguyên nhảy vọt là `96` và `98` tại **$269$ hồ sơ** trên toàn tập có nhãn, trong đó có **$138$ hồ sơ** nằm trong tập *Train*. Về mặt thời gian, một khách hàng không thể phát sinh $96$ hay $98$ kỳ trễ hạn $30$–$90$ ngày chỉ trong khoảng quan sát $2$ năm; đây là các mã quy ước đặc biệt (*sentinel codes*, thường biểu thị trạng thái từ chối tiết lộ/xóa nợ hoặc mã hệ thống khác). Tuy nhiên, khảo sát nhãn trên tập *Train* cho thấy nhóm $138$ hồ sơ mang mã `96/98` có tỷ lệ vỡ nợ lên tới **$59{,}42\%$** (gấp gần $9$ lần mức trung bình $6{,}68\%$). Vì vậy, không thể để nguyên con số `96, 98` như biến lượng số liên tục, nhưng cũng tuyệt đối không được xóa bỏ thông tin này mà phải tách riêng thành một biến cờ nhị phân trước khi che khuyết giá trị đếm gốc.
2. **Ngoại lai cực đoan ở các biến tỷ số và lỗi nhập liệu tuổi trong *Give Me Some Credit*:**
   - Biến `RevolvingUtilizationOfUnsecuredLines` theo định nghĩa thông thường nằm trong đoạn $[0, 1]$, nhưng trên tập *Train* có giá trị cực đại lên tới **$50.708{,}0$**. Khung bên phải của Hình 2.4 chỉ ra rằng hiện tượng vượt hạn mức (`utilization > 1`) không phải nhiễu ngẫu nhiên thuần túy: chỉ có **$1{,}48\%$** hồ sơ lớp $0$ có tỷ lệ sử dụng lớn hơn $1$, trong khi ở lớp vỡ nợ ($y = 1$) tỷ lệ này vọt lên tới **$12{,}09\%$**.
   - Biến `DebtRatio` trên tập *Train* có trung vị hợp lý là $0{,}3678$ nhưng cực đại lên tới **$329.664{,}0$**. Nguyên nhân đến từ cách ghi nhận dữ liệu nguồn: khi `MonthlyIncome` bị khuyết hoặc bằng $0$, hệ thống đã chia nghĩa vụ nợ tuyệt đối hàng tháng cho mẫu số quy ước $1$, biến tỷ số tương đối thành số tiền nợ tuyệt đối hàng nghìn đô-la.
   - Biến `age` trên toàn bộ $150.000$ hồ sơ có đúng **$1$ bản ghi mang giá trị phi lý `age = 0`** ($0$ bản ghi trong tập *Train*, rơi vào phần dữ liệu kiểm định/kiểm thử), khẳng định sự cần thiết của quy tắc kiểm tra miền hợp lệ tổng quát (`age > 0`) trong hàm tiền xử lý.
3. **Giá trị quy ước `DAYS_EMPLOYED = 365243` và mã `"XNA"` trong *Home Credit Default Risk*:**
   - Trong `application_train.csv`, các cột thời gian đều ghi nhận bằng số ngày âm tính lùi về trước ngày nộp đơn (ví dụ `DAYS_BIRTH < 0`), nhưng cột thâm niên làm việc hiện tại `DAYS_EMPLOYED` lại chứa giá trị dương cố định **`365243`** (tương đương hơn $1.000$ năm trong tương lai) ở **$55.374$ hồ sơ** toàn tập và **$33.122$ hồ sơ** trên tập *Train* (chiếm **$17{,}95\%$**). Đối chiếu chéo trên tập *Train* cho thấy toàn bộ $33.122$ hồ sơ này khớp với nhóm khách hàng có `ORGANIZATION_TYPE = "XNA"` (chủ yếu là người nghỉ hưu hoặc hưởng trợ cấp xã hội không có đơn vị sử dụng lao động hiện tại), với tỷ lệ vỡ nợ chỉ **$5{,}41\%$** so với **$8{,}66\%$** ở nhóm có số ngày làm việc âm bình thường. Nếu không chuyển giá trị dương `365243` về `NaN`, mọi phép tính trung bình, chuẩn hóa hay hồi quy tuyến tính trên thâm niên làm việc đều bị phá hỏng hoàn toàn.
   - Ngoài `ORGANIZATION_TYPE`, chuỗi ký tự `"XNA"` còn xuất hiện ở biến giới tính `CODE_GENDER` tại **$4$ hồ sơ** trên toàn tập ($1$ hồ sơ trên tập *Train*), cần được chuẩn hóa đồng nhất về giá trị khuyết `NaN`. Các biến tiền tệ như `AMT_INCOME_TOTAL` cũng thể hiện phân phối lệch phải rất mạnh (trung vị trên tập *Train* là $148.500{,}0$ nhưng giá trị cực đại lên tới $18.000.090{,}0$, gấp hơn $121$ lần trung vị).

### 2.2.4. Phân bố đặc trưng theo nhãn mục tiêu và cấu trúc tương quan

Sự tách biệt phân phối của các đặc trưng tiêu biểu theo hai lớp nhãn trên tập *Train* được minh họa tại Hình 2.4 và Hình 2.5:

- **Trên Give Me Some Credit (Hình 2.4):** Trong đoạn $[0, 1]$, mật độ xác suất của `RevolvingUtilizationOfUnsecuredLines` ở lớp không vỡ nợ ($y = 0$) tập trung dày đặc sát mốc $0$ (trung vị **$0{,}1334$**) rồi giảm đơn điệu, trái ngược hẳn với lớp vỡ nợ ($y = 1$) có mật độ dâng cao dần về sát ngưỡng cạn kiệt hạn mức $1{,}0$ (trung vị **$0{,}8433$**) kèm $12{,}09\%$ hồ sơ vượt ngưỡng $1$. Theo chiều nhân khẩu học, nhóm khách hàng vỡ nợ trên tập *Train* cũng trẻ hơn đáng kể so với nhóm trả nợ tốt (tuổi trung vị **$46{,}0$ tuổi** ở lớp $1$ so với **$52{,}0$ tuổi** ở lớp $0$).
- **Trên Home Credit Default Risk (Hình 2.5):** Điểm đánh giá ngoại sinh `EXT_SOURCE_3` thể hiện năng lực phân tách đơn biến rất rõ nét: phân phối của lớp trả nợ tốt ($y = 0$) lệch sang vùng điểm cao với trung vị **$0{,}5460$**, trong khi phân phối của lớp vỡ nợ ($y = 1$) dịch mạnh về vùng điểm thấp với trung vị chỉ còn **$0{,}3791$**. Xu hướng rủi ro giảm dần theo độ tuổi cũng lặp lại nhất quán trên bộ dữ liệu thứ hai này, với tuổi trung vị trên tập *Train* đạt **$43{,}45$ tuổi** ở lớp $0$ so với **$39{,}06$ tuổi** ở lớp $1$.

![Phân bố tỷ lệ sử dụng hạn mức tín chấp theo nhãn trên tập Train của Give Me Some Credit](../reports/eda/figures/hinh_3_3.png)

*Hình 2.4. Phân bố mật độ của `RevolvingUtilizationOfUnsecuredLines` trong đoạn $[0, 1]$ (trái) và tỷ lệ hồ sơ vượt ngưỡng $1$ (phải) theo nhãn trên tập Train của Give Me Some Credit (trích xuất từ `reports/eda/figures/hinh_3_3.png`).*

![Phân bố điểm tín dụng ngoại sinh EXT_SOURCE_3 theo nhãn trên tập Train của Home Credit](../reports/eda/figures/hinh_3_5.png)

*Hình 2.5. Phân bố mật độ của điểm ngoại sinh `EXT_SOURCE_3` (trên các bản ghi có giá trị quan sát) theo nhãn trên tập Train của Home Credit Default Risk (trích xuất từ `reports/eda/figures/hinh_3_5.png`).*

Phân tích tương quan tuyến tính Pearson trên tập *Train* làm sáng tỏ hai hiện tượng quan trọng định hướng trực tiếp cho thiết kế mô hình ở Chương 3:
1. **Tương quan giả tạo do mã đặc biệt trên *Give Me Some Credit*:** Khi tính trực tiếp trên dữ liệu thô tập *Train*, hệ số tương quan Pearson giữa hai cột `NumberOfTime60-89DaysPastDueNotWorse` và `NumberOfTimes90DaysLate` cao bất thường ở mức **$r = 0{,}9915$**, bởi các bản ghi mang mã `96` hoặc `98` luôn nhận đồng thời giá trị khổng lồ này ở cả ba cột trễ hạn. Ngay sau khi che các mã `96/98` về `NaN`, hệ số tương quan thực chất giữa hai khung trễ hạn này trên tập *Train* giảm xuống chỉ còn **$r = 0{,}2913$** — cho thấy chúng cung cấp hai nguồn tín hiệu rủi ro bổ sung cho nhau chứ không hề dư thừa.
2. **Đa cộng tuyến cấu trúc trên *Home Credit Default Risk*:** Giữa số tiền cấp tín dụng `AMT_CREDIT` và giá trị mặt hàng vay mua `AMT_GOODS_PRICE` trên tập *Train* tồn tại tương quan tuyến tính rất chặt với **$r = 0{,}9870$** (cùng hàng loạt cụm biến diện tích tòa nhà có ba thống kê trung bình `_AVG`, trung vị `_MEDI` và yếu vị `_MODE` gần như trùng nhau). Với mô hình cây như LightGBM, các biến tương quan cao chỉ chia sẻ độ lợi tách nút mà không làm suy biến dự đoán; nhưng với mô hình Hồi quy Logistic Scorecard, đây là nguồn gây bất ổn dấu hệ số hồi quy, đòi hỏi phải kiến tạo biến tỷ số tài chính (`credit_goods_ratio = AMT_CREDIT / AMT_GOODS_PRICE`) kết hợp bước lọc tương quan cặp trên không gian WoE ($|r_{\text{WoE}}| < 0{,}80$) và kiểm soát $\text{VIF}$.

---

## 2.3. Làm sạch, biến đổi đặc trưng và chiến lược chia tập tránh rò rỉ dữ liệu

### 2.3.1. Chiến lược phân chia Train / Validation / Test chống rò rỉ dữ liệu

Vì các tệp kiểm thử cuộc thi trên Kaggle (`cs-test.csv` và `application_test.csv`) không công bố nhãn mục tiêu, toàn bộ dữ liệu có nhãn của mỗi bộ được chia thành ba tập độc lập theo tỷ lệ xấp xỉ **$60\%$ Huấn luyện (*Train*) / $20\%$ Kiểm định (*Validation*) / $20\%$ Kiểm thử nội bộ (*Test*)** với hạt giống ngẫu nhiên cố định `SEED = 42` trước khi thực hiện bất kỳ phép học tham số nào:

- **Cơ chế chia phân tầng gom nhóm hồ sơ trùng trên *Give Me Some Credit* (`02a`):** Kiểm tra toàn bộ $150.000$ bản ghi của `cs-training.csv` phát hiện có **$1.000$ bản ghi** thuộc các cụm có giá trị trùng khớp tuyệt đối trên cả $10$ thuộc tính gốc (tạo ra $646$ bản ghi trùng dư). Nếu chia phân tầng ngẫu nhiên theo dòng thông thường, các bản ghi có vector đặc trưng giống hệt nhau có thể vừa nằm ở tập *Train* vừa rơi sang tập *Validation* hoặc *Test*, gây rò rỉ bản sao giữa các tập. Để triệt tiêu nguy cơ này, quy trình tính mã băm trên bộ $10$ thuộc tính gốc (`profile_groups`) và áp dụng `StratifiedGroupKFold` (`random_state = 42`): bước một chia $5$ phần để tách $1$ phần làm tập *Test* ($30.000$ hồ sơ), bước hai chia $4$ phần trên $120.000$ hồ sơ phát triển còn lại để tách tập *Train* ($89.998$ hồ sơ) và tập *Validation* ($30.002$ hồ sơ). Các kiểm định tự động (`assert`) xác nhận ba tập hoàn toàn rời nhau cả về khóa `row_id` lẫn nhóm hồ sơ đặc trưng.
- **Cơ chế chia phân tầng hai chặng trên *Home Credit Default Risk* (`02b`):** Sau khi kiểm tra tính duy nhất của khóa `SK_ID_CURR` và xác nhận không có sự chồng lấn ID giữa `application_train.csv` với `application_test.csv`, $307.511$ hồ sơ có nhãn được chia phân tầng theo `TARGET` bằng `train_test_split` (`random_state = 42`): chặng đầu tách $20\%$ làm tập *Test* ($61.503$ hồ sơ), chặng sau tách $25\%$ của $80\%$ còn lại làm tập *Validation* ($61.502$ hồ sơ) và giữ $184.506$ hồ sơ cho tập *Train*.

Bảng 2.6 tổng hợp số lượng bản ghi, số ca vỡ nợ, tỷ lệ lớp dương và trọng số lớp cân bằng $\omega_c = \frac{N_{\text{train}}}{2 N_{\text{train}, c}}$ được ước lượng duy nhất từ tập *Train* (lưu tại `train/sample_weight.csv`). Tỷ lệ lớp dương được bảo toàn đồng đều đến chữ số thập phân thứ hai xuyên suốt cả ba tập trên mỗi bộ dữ liệu.

**Bảng 2.6.** Thống kê phân chia các tập dữ liệu và trọng số lớp học từ tập *Train* (`SEED = 42`)

| Bộ dữ liệu | Tập dữ liệu (*Split*) | Số lượng hồ sơ | Số hồ sơ lớp $1$ | Tỷ lệ lớp $1$ (%) | Trọng số lớp học trên *Train* ($\omega_0 \, / \, \omega_1$) |
|---|---|---:|---:|---:|---|
| *Give Me Some Credit* | `Train` ($\approx 60\%$) | $89.998$ | $6.015$ | $6{,}6835$ | $\omega_0 = 0{,}5358$ ; $\omega_1 = 7{,}4811$ |
| | `Validation` ($\approx 20\%$) | $30.002$ | $2.006$ | $6{,}6862$ | *(Không gán trọng số khi đánh giá)* |
| | `Test` nội bộ ($20\%$) | $30.000$ | $2.005$ | $6{,}6833$ | *(Giữ nguyên phân bố gốc, khóa đến đánh giá cuối)* |
| | `Competition` (không nhãn) | $101.503$ | — | — | *(Chỉ dùng xuất dự đoán, không tính độ đo)* |
| *Home Credit Default Risk* | `Train` ($60\%$) | $184.506$ | $14.895$ | $8{,}0729$ | $\omega_0 = 0{,}5439$ ; $\omega_1 = 6{,}1936$ |
| | `Validation` ($20\%$) | $61.502$ | $4.965$ | $8{,}0729$ | *(Không gán trọng số khi đánh giá)* |
| | `Test` nội bộ ($20\%$) | $61.503$ | $4.965$ | $8{,}0728$ | *(Giữ nguyên phân bố gốc, khóa đến đánh giá cuối)* |
| | `Competition` (không nhãn) | $48.744$ | — | — | *(Chỉ dùng xuất dự đoán, không tính độ đo)* |

### 2.3.2. Làm sạch dữ liệu và kiến tạo đặc trưng (Feature Engineering)

Các phép làm sạch theo quy tắc miền xác định (*deterministic domain rules* — không học tham số thống kê giữa các dòng) và phép kiến tạo đặc trưng nghiệp vụ được thiết kế riêng cho từng bộ dữ liệu:

#### a) Quy trình làm sạch và tạo đặc trưng cho Give Me Some Credit (`02a`)

Từ $10$ thuộc tính gốc, hàm `engineer()` thực hiện chuỗi chuẩn hóa logic và tạo biến dẫn xuất thành **$12$ đặc trưng cơ sở**:
1. **Lọc miền giá trị hợp lệ:** Chuyển các giá trị $\pm\infty$ và mọi giá trị âm phi vật lý về `NaN`; áp đặt điều kiện `age > 0` (đưa trường hợp lỗi `age = 0` về `NaN`).
2. **Tách tín hiệu mã đặc biệt và tổng hợp trễ hạn:** Đánh dấu sự xuất hiện của mã `96` hoặc `98` ở bất kỳ cột nào trong ba cột quá hạn sang biến nhị phân mới `late_special_code` $\in \{0, 1\}$, sau đó thay thế các ô mang mã `96/98` trên ba cột gốc bằng `NaN`. Tiếp theo, tính tổng số lần trễ hạn thực tế trên cả ba khung kỳ hạn `late_count_total` (chỉ xác định khi cả ba cột đều có giá trị quan sát hợp lệ).
3. **Chuẩn hóa tỷ số tài chính:** Chỉ giữ lại giá trị tỷ lệ nợ trên thu nhập dưới tên mới `dti_proxy` đối với những hồ sơ có `MonthlyIncome > 0` (các hồ sơ thiếu thu nhập hoặc thu nhập bằng $0$ được chuyển `dti_proxy` thành `NaN` để loại bỏ hoàn toàn các con số nợ tuyệt đối hàng trăm nghìn làm nhiễu thang đo), đồng thời chuẩn hóa tên biến tỷ lệ sử dụng hạn mức thành `credit_utilization`.

#### b) Quy trình làm sạch và tổng hợp đặc trưng đa bảng cho Home Credit Default Risk (`02b` & `02c`)

Trên *Home Credit Default Risk*, quy trình `02b_HomeCredit_Preprocessing.ipynb` kết hợp làm sạch bảng hồ sơ chính với tổng hợp đặc trưng từ toàn bộ $6$ bảng lịch sử (đọc theo từng khối `chunksize = 500.000` dòng để tối ưu bộ nhớ):
1. **Làm sạch và tạo tỷ số tài chính trên bảng hồ sơ chính:**
   - Chuyển toàn bộ các giá trị dương bất thường của `DAYS_EMPLOYED` (bao gồm mã `365243`) về `NaN`; thay mã chuỗi `"XNA"` tại `CODE_GENDER` và `ORGANIZATION_TYPE` bằng `NaN`.
   - Quy đổi hai biến ngày âm `DAYS_BIRTH` và `DAYS_EMPLOYED` sang đơn vị năm dương dễ diễn giải là `age_years` và `employment_years` (chia cho $365{,}25$ và bỏ hai cột gốc, còn lại $118$ cột gốc).
   - Kiến tạo $4$ tỷ số đánh giá sức chịu đựng tài chính (chỉ thực hiện phép chia khi mẫu số dương, ngược lại gán `NaN`): tỷ lệ vốn vay trên thu nhập `credit_income_ratio` (`AMT_CREDIT / AMT_INCOME_TOTAL`), tỷ lệ khoản trả góp định kỳ trên thu nhập `annuity_income_ratio` (`AMT_ANNUITY / AMT_INCOME_TOTAL`), tỷ lệ vốn vay trên giá trị hàng hóa `credit_goods_ratio` (`AMT_CREDIT / AMT_GOODS_PRICE`) và thu nhập bình quân đầu người trong hộ `income_per_family_member` (`AMT_INCOME_TOTAL / CNT_FAM_MEMBERS`).
2. **Tổng hợp đa bảng chống rò rỉ thời gian (*Temporal-safe Multi-table Aggregation*):**
   - Để đảm bảo không một sự kiện nào xảy ra sau thời điểm khách hàng nộp đơn vay hiện tại (mốc thời gian $0$) lọt vào vector đặc trưng, mọi bảng phụ đều được lọc chặt theo dấu thời gian âm trước khi gom nhóm theo `SK_ID_CURR`: `DAYS_CREDIT < 0` và `DAYS_CREDIT_UPDATE <= 0` trên `bureau.csv`; `MONTHS_BALANCE < 0` trên `bureau_balance.csv`, `POS_CASH_balance.csv` và `credit_card_balance.csv`; `DAYS_DECISION < 0` trên `previous_application.csv`; `DAYS_ENTRY_PAYMENT < 0` và `DAYS_INSTALMENT < 0` trên `installments_payments.csv`. Mọi phép tổng hợp dưới đây chỉ cộng gộp dọc theo các dòng lịch sử thuộc về từng mã `SK_ID_CURR` riêng lẻ (ghép `one_to_one` với bảng hồ sơ), không chia sẻ bất kỳ tham số thống kê nào giữa các khách hàng khác nhau.
   - Tổng cộng **$29$ đặc trưng lịch sử** được trích xuất từ $6$ bảng:
     - Từ `bureau.csv` ($7$ biến): tổng số khoản vay cũ `bureau_loans`, số khoản vay đang hoạt động `bureau_active_loans`, số ngày quá hạn lớn nhất `bureau_days_overdue_max`, tổng hạn mức `bureau_AMT_CREDIT_SUM`, tổng dư nợ `bureau_AMT_CREDIT_SUM_DEBT`, tổng nợ quá hạn `bureau_AMT_CREDIT_SUM_OVERDUE` và tỷ lệ dư nợ trên tổng tín dụng `bureau_debt_to_credit`.
     - Từ `bureau_balance.csv` ($3$ biến, qua ánh xạ `SK_ID_BUREAU` $\to$ `SK_ID_CURR` trên các tháng có mã trạng thái thuộc `0–5, C`): tổng số tháng theo dõi `bureau_balance_months`, số tháng trễ hạn (`STATUS` thuộc `1–5`) `bureau_balance_late_months` và tỷ lệ tháng trễ hạn `bureau_balance_late_rate`.
     - Từ `previous_application.csv` ($4$ biến): tổng số đơn đăng ký cũ `previous_applications`, số đơn được duyệt `previous_approved`, số đơn bị từ chối `previous_refused` và tỷ lệ bị từ chối `previous_refused_rate`.
     - Từ `installments_payments.csv` ($4$ biến, với số ngày trả trễ mỗi kỳ $\text{DPD} = \max(\text{DAYS\_ENTRY\_PAYMENT} - \text{DAYS\_INSTALMENT}, 0)$): tổng số dòng thanh toán `installments_payment_rows`, số kỳ trả trễ `installments_late_rows`, số ngày trễ tối đa `installments_days_late_max` và tỷ lệ kỳ trả trễ `installments_late_rate`.
     - Từ `POS_CASH_balance.csv` ($4$ biến): số tháng quan sát `pos_months`, số tháng có `SK_DPD > 0` (`pos_late_months`), số ngày quá hạn cao nhất `pos_days_late_max` và tỷ lệ tháng quá hạn `pos_late_rate`.
     - Từ `credit_card_balance.csv` ($7$ biến): số tháng sao kê `card_months`, số tháng quá hạn `card_late_months`, số ngày quá hạn cao nhất `card_days_late_max`, tổng dư nợ thẻ `card_balance_sum`, tổng hạn mức thực tế `card_limit_sum`, tỷ lệ sử dụng thẻ `card_utilization` và tỷ lệ tháng quá hạn thẻ `card_late_rate`.
   - Cuối cùng, đối với $6$ biến đếm gốc đại diện cho sự hiện diện dữ liệu ở $6$ bảng phụ (`bureau_loans`, `bureau_balance_months`, `previous_applications`, `installments_payment_rows`, `pos_months`, `card_months`), hệ thống sinh thêm **$6$ biến cờ nhị phân `*_available`** $\in \{0, 1\}$ trước khi điền $0$ cho các khách hàng không có dòng lịch sử tương ứng, trong khi giữ nguyên `NaN` ở các biến tỷ số/cực đại không xác định. Kết quả thu được tập đặc trưng hợp nhất gồm đúng **$118 + 6 + 29 + 6 = 159$ thuộc tính** ($143$ thuộc tính số và $16$ thuộc tính phân loại).
3. **Phương án dự phòng chỉ sử dụng bảng hồ sơ chính (`02c_HomeCredit_Application_Only.ipynb`):** Để phục vụ kịch bản kiểm thử nhanh khi môi trường thiếu $6$ tệp lịch sử dung lượng lớn, notebook `02c` xây dựng một nhánh tiền xử lý độc lập chỉ đọc `application_train.csv` và `application_test.csv` (với cùng phép chia Stratified $60/20/20$, `SEED = 42` và chuẩn hóa `age_years`, `DAYS_EMPLOYED`, `CODE_GENDER`), xuất kết quả riêng vào thư mục `data/processed/home_credit_application_only/` để không bao giờ ghi đè lên tập dữ liệu đa bảng đầy đủ của `02b`. Trong toàn bộ các thực nghiệm chính thức của báo cáo, dữ liệu đa bảng đầy đủ từ `02b` luôn được sử dụng.

### 2.3.3. Thiết kế ba hệ biểu diễn đầu vào theo họ mô hình

Từ các tập đã chia tách ở Mục 2.3.1, hai bộ biến đổi chuẩn `scikit-learn` (`CreditPreprocessor` cho *Give Me Some Credit* và `HomeCreditPreprocessor` cho *Home Credit*) được **khớp (`fit`) duy nhất trên tập `Train`**, lưu toàn bộ tham số đã học ra đĩa (`numeric_fit.csv`, `woe_bins.csv`, `iv.csv`, `summary.json`), rồi áp dụng cố định (`transform`) sang cả bốn tập `Train`, `Validation`, `Test` và `Competition` để xuất ra ba hệ biểu diễn tương thích với từng họ thuật toán:

1. **Hệ biểu diễn gốc / đặc trưng tổng hợp trước điền khuyết (`raw.csv` — $10$ cột ở GMSC; `features.csv.gz` — $159$ cột ở Home Credit):** Bảo toàn nguyên trạng các giá trị `NaN` tự nhiên và các biến phân loại gốc. Đây là đầu vào bắt buộc cho quy trình kiểm định chéo *Fold-safe WoE* ở Chương 3 (nơi mọi ngưỡng cắt ngoại lai, phân giỏ và giá trị WoE phải được ước lượng lại từ đầu bên trong từng fold huấn luyện).
2. **Hệ biểu diễn số hóa đầy đủ không khuyết (`numeric.csv` — $19$ cột ở GMSC; `numeric.csv.gz` — $356$ cột ở Home Credit):**
   - *Cắt ngưỡng ngoại lai (Winsorization học trên `Train`):* Trên *Give Me Some Credit*, $10$ biến số có đuôi lệch phải được chặn trần tại phân vị thứ $99\%$ của tập *Train* (ví dụ trần `MonthlyIncome` là $25.000{,}0$, trần `credit_utilization` là $1{,}0883$, trần `dti_proxy` là $2{,}9295$, trần `late_count_total` là $5{,}0$). Trên *Home Credit*, mọi biến số liên tục có trên $10$ giá trị phân biệt được chặn hai đầu theo cặp phân vị $[1\%, 99\%]$ của tập *Train*.
   - *Điền khuyết kèm cờ báo thiếu:* Các ô số bị khuyết được điền bằng **trung vị tập `Train`** (sau khi cắt ngưỡng), đồng thời ghép thêm các cột nhị phân `*_missing` cho mọi biến số có phát sinh khuyết trên tập *Train* ($7$ cột cờ ở GMSC nâng tổng số chiều từ $12$ lên **$19$ cột**; $88$ cột cờ ở Home Credit).
   - *Mã hóa biến phân loại an toàn với hạng mục hiếm (trên Home Credit):* Với mỗi biến trong $16$ biến phân loại, chỉ các hạng mục xuất hiện từ $\max(25, \, 0{,}005 \times N_{\text{train}}) = 923$ hồ sơ trở lên trên tập *Train* mới được giữ làm danh mục chính; các hạng mục thưa hơn hoặc hạng mục lạ xuất hiện ở tập *Validation/Test* được gom chung vào cột `<other>`, còn giá trị thiếu được tách thành cột `<missing>`, sinh ra $125$ cột chỉ báo one-hot. Ghép $143$ biến số đã điền trung vị, $88$ cờ báo thiếu và $125$ cột one-hot tạo thành ma trận số hữu hạn tuyệt đối gồm **$356$ đặc trưng**, phục vụ huấn luyện LightGBM và chuẩn hóa đầu vào cho mạng học sâu TabNet.
3. **Hệ biểu diễn mã hóa Weight of Evidence tham chiếu (`woe.csv` — $12$ cột ở GMSC; `woe.csv.gz` — $159$ cột ở Home Credit):**
   - Trên tập *Train*, các biến số có trên $10$ giá trị phân biệt được chia tối đa $10$ giỏ theo các điểm cắt phân vị thập phân (`deciles`), các biến rời rạc ít giá trị được tách theo từng mức quan sát, kết hợp một giỏ riêng cho `Missing` (và giỏ `Other` cho hạng mục phân loại hiếm trên Home Credit), sau đó tính $\text{WoE}$ và $\text{IV}$ với hệ số làm trơn Laplace $\alpha = 0{,}5$ theo đúng Công thức (1.20)–(1.21).
   - Bảng 2.7 liệt kê $6$ đặc trưng có chỉ số $\text{IV}$ tham chiếu cao nhất ước lượng trên toàn bộ tập *Train* của mỗi bộ dữ liệu (từ `iv.csv`). Trên *Give Me Some Credit*, năm biến phản ánh trực tiếp tần suất quá hạn và tỷ lệ sử dụng hạn mức đều đạt $\text{IV} > 0{,}60$ (cao nhất là `late_count_total` với $\text{IV} = 1{,}4909$ và `credit_utilization` với $\text{IV} = 1{,}1281$); rà soát nghiệp vụ xác nhận đây là các biến quan sát trong $2$ năm quá khứ trước kỳ dự báo chứ không phải rò rỉ từ nhãn tương lai, lý giải vì sao khả năng phân tách tiềm năng trên bộ dữ liệu này rất cao. Ngược lại, trên *Home Credit Default Risk*, biến mạnh nhất là `EXT_SOURCE_3` có $\text{IV} = 0{,}3350$, kế đến là `EXT_SOURCE_2` ($\text{IV} = 0{,}2985$), `EXT_SOURCE_1` ($\text{IV} = 0{,}1550$), thâm niên làm việc `employment_years` ($\text{IV} = 0{,}1108$) và tỷ lệ nợ tại trung tâm tín dụng `bureau_debt_to_credit` ($\text{IV} = 0{,}1039$), cho thấy sức mạnh dự báo phân tán trên sự kết hợp giữa nguồn điểm bên ngoài, sự ổn định nghề nghiệp và các đặc trưng tổng hợp lịch sử đa bảng.

**Bảng 2.7.** Top $6$ đặc trưng có giá trị thông tin ($\text{IV}$) tham chiếu cao nhất ước lượng trên tập *Train* của từng bộ dữ liệu

| Thứ hạng | Give Me Some Credit (`12` biến cơ sở) | $\text{IV}_{\text{train}}$ | Home Credit Default Risk (`159` biến tổng hợp) | $\text{IV}_{\text{train}}$ |
|:---:|---|---:|---|---:|
| 1 | `late_count_total` | $1{,}4909$ | `EXT_SOURCE_3` | $0{,}3350$ |
| 2 | `credit_utilization` | $1{,}1281$ | `EXT_SOURCE_2` | $0{,}2985$ |
| 3 | `NumberOfTimes90DaysLate` | $0{,}9223$ | `EXT_SOURCE_1` | $0{,}1550$ |
| 4 | `NumberOfTime30-59DaysPastDueNotWorse` | $0{,}7595$ | `employment_years` | $0{,}1108$ |
| 5 | `NumberOfTime60-89DaysPastDueNotWorse` | $0{,}6153$ | `bureau_debt_to_credit` | $0{,}1039$ |
| 6 | `age` | $0{,}2580$ | `AMT_GOODS_PRICE` | $0{,}0940$ |

> **Quy ước sử dụng các tệp WoE tĩnh:** Các tệp `woe.csv(.gz)`, `woe_bins.csv` và `iv.csv` sinh ở bước tiền xử lý tổng thể đã sử dụng nhãn của toàn bộ tập `Train`, do đó chỉ được dùng để kiểm định cấu trúc dữ liệu (schema gate) hoặc huấn luyện cuối trên toàn tập `Train`. Khi thực hiện kiểm định chéo $K$-Fold bên trong tập `Train` để chọn siêu tham số cho mô hình Scorecard ở Chương 3, hệ thống không đọc `woe.csv(.gz)` mà đọc bản `raw.csv` / `features.csv.gz` và khớp lại bộ mã hóa WoE riêng trong từng fold huấn luyện nhằm ngăn chặn tuyệt đối rò rỉ nhãn giữa các fold.

<div style="page-break-after: always;"></div>

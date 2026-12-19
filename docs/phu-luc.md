# PHỤ LỤC

Phụ lục này tập hợp các bảng từ điển mô tả toàn bộ không gian thuộc tính của hai bộ dữ liệu, bảng thống kê chỉ số giá trị thông tin ($\text{IV}$) và danh mục đặc trưng bảng điểm tín dụng trên tập huấn luyện, các đoạn mã nguồn cốt lõi đảm bảo nguyên tắc chống rò rỉ dữ liệu cùng đường dẫn kho lưu trữ phục vụ tái lập toàn bộ thực nghiệm của Nhóm 14.

---

## Phụ lục A. Từ điển toàn bộ thuộc tính dữ liệu và đặc trưng kiến tạo

### A.1. Không gian đặc trưng đầy đủ của bộ dữ liệu Give Me Some Credit

Bảng A.1 trình bày toàn bộ $19$ cột đặc trưng trong biểu diễn số hóa `numeric.csv` của *Give Me Some Credit* (gồm $12$ đặc trưng cơ sở sau bước làm sạch/kiến tạo từ $10$ cột gốc và $7$ biến cờ chỉ báo khuyết thiếu), đi kèm ngưỡng cắt ngoại lai phân vị $99\%$ (`upper_cap`) và giá trị điền trung vị (`median`) thực tế học được từ tập `Train` ($89.998$ hồ sơ, trích từ `data/processed/give_me_some_credit/numeric_fit.csv`).

**Bảng A.1.** Danh mục toàn bộ $19$ đặc trưng đầu vào và tham số khớp trên tập `Train` của *Give Me Some Credit*

| STT | Tên đặc trưng trong `numeric.csv` | Nguồn gốc / Quy tắc biến đổi | Trần phân vị $99\%$ (`upper_cap`) | Trung vị điền khuyết (`median`) |
|:---:|---|---|---:|---:|
| 1 | `age` | Gốc (`age > 0`; giá trị $\le 0$ đưa về `NaN`) | *(Không cắt trần)* | $52{,}0000$ |
| 2 | `MonthlyIncome` | Gốc (`MonthlyIncome >= 0`) | $25.000{,}0000$ | $5.400{,}0000$ |
| 3 | `NumberOfOpenCreditLinesAndLoans` | Gốc (số khoản vay và hạn mức tín dụng đang mở) | $24{,}0000$ | $8{,}0000$ |
| 4 | `NumberRealEstateLoansOrLines` | Gốc (số khoản vay thế chấp bất động sản) | $4{,}0000$ | $1{,}0000$ |
| 5 | `NumberOfDependents` | Gốc (số người phụ thuộc trong hộ gia đình) | $4{,}0000$ | $0{,}0000$ |
| 6 | `NumberOfTime30-59DaysPastDueNotWorse` | Gốc sau khi che mã quy ước `96, 98` về `NaN` | $3{,}0000$ | $0{,}0000$ |
| 7 | `NumberOfTime60-89DaysPastDueNotWorse` | Gốc sau khi che mã quy ước `96, 98` về `NaN` | $2{,}0000$ | $0{,}0000$ |
| 8 | `NumberOfTimes90DaysLate` | Gốc sau khi che mã quy ước `96, 98` về `NaN` | $2{,}0000$ | $0{,}0000$ |
| 9 | `late_special_code` | Biến kiến tạo: bằng $1$ nếu xuất hiện mã `96` hoặc `98` ở $3$ cột quá hạn | *(Biến nhị phân $0/1$)* | $0{,}0000$ |
| 10 | `late_count_total` | Biến kiến tạo: tổng số lần trễ hạn thực tế trên cả $3$ khung kỳ hạn | $5{,}0000$ | $0{,}0000$ |
| 11 | `dti_proxy` | Biến kiến tạo: `DebtRatio` chỉ giữ khi `MonthlyIncome > 0` | $2{,}9295$ | $0{,}2930$ |
| 12 | `credit_utilization` | Chuẩn hóa từ `RevolvingUtilizationOfUnsecuredLines >= 0` | $1{,}0883$ | $0{,}1544$ |
| 13 | `MonthlyIncome_missing` | Cờ nhị phân báo khuyết `MonthlyIncome` | — | — |
| 14 | `NumberOfDependents_missing` | Cờ nhị phân báo khuyết `NumberOfDependents` | — | — |
| 15 | `NumberOfTime30-59DaysPastDueNotWorse_missing` | Cờ nhị phân báo khuyết sau khi che mã `96/98` | — | — |
| 16 | `NumberOfTime60-89DaysPastDueNotWorse_missing` | Cờ nhị phân báo khuyết sau khi che mã `96/98` | — | — |
| 17 | `NumberOfTimes90DaysLate_missing` | Cờ nhị phân báo khuyết sau khi che mã `96/98` | — | — |
| 18 | `late_count_total_missing` | Cờ nhị phân báo khuyết tổng lần quá hạn | — | — |
| 19 | `dti_proxy_missing` | Cờ nhị phân báo khuyết tỷ số nợ hợp lệ (`MonthlyIncome <= 0` hoặc thiếu) | — | — |

---

### A.2. Phân nhóm toàn bộ $122$ cột thuộc tính của bảng chính Home Credit Default Risk

Do bảng `application_train.csv` chứa $122$ cột gốc, Bảng A.2 gom nhóm có hệ thống toàn bộ $122$ trường dữ liệu theo đúng tên cột chính xác trong tệp nguồn để tiện tra cứu mà không bỏ sót bất kỳ trường nào.

**Bảng A.2.** Hệ thống toàn bộ $122$ cột dữ liệu gốc của bảng `application_train.csv` (*Home Credit Default Risk*)

| Nhóm thuộc tính | Số cột | Danh sách tên trường chính xác trong tệp dữ liệu | Mô tả nội dung nghiệp vụ |
|---|---:|---|---|
| **1. Định danh & Mục tiêu** | $2$ | `SK_ID_CURR`, `TARGET` | Khóa chính định danh hồ sơ vay hiện tại và nhãn khó khăn thanh toán $\{0, 1\}$ |
| **2. Thông tin hợp đồng vay & Thời điểm nộp đơn** | $8$ | `NAME_CONTRACT_TYPE`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `NAME_TYPE_SUITE`, `WEEKDAY_APPR_PROCESS_START`, `HOUR_APPR_PROCESS_START` | Loại khoản vay (tiền mặt / quay vòng), thu nhập tổng, số tiền cấp tín dụng, khoản trả góp định kỳ, giá hàng hóa mua trả góp, người đi cùng và thứ/giờ nộp hồ sơ |
| **3. Nhân khẩu học, Tài sản, Gia đình & Nghề nghiệp** | $16$ | `CODE_GENDER`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `CNT_CHILDREN`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH`, `OWN_CAR_AGE`, `OCCUPATION_TYPE`, `CNT_FAM_MEMBERS`, `ORGANIZATION_TYPE` | Giới tính, sở hữu ô tô/bất động sản, tuổi xe, số con, quy mô hộ, nguồn thu nhập, học vấn, hôn nhân, loại chỗ ở, ngày sinh/ngày làm việc/ngày đăng ký/ngày cấp giấy tờ (số ngày âm) và lĩnh vực tổ chức làm việc |
| **4. Xếp hạng khu vực & Cờ đối chiếu địa chỉ** | $9$ | `REGION_POPULATION_RELATIVE`, `REGION_RATING_CLIENT`, `REGION_RATING_CLIENT_W_CITY`, `REG_REGION_NOT_LIVE_REGION`, `REG_REGION_NOT_WORK_REGION`, `LIVE_REGION_NOT_WORK_REGION`, `REG_CITY_NOT_LIVE_CITY`, `REG_CITY_NOT_WORK_CITY`, `LIVE_CITY_NOT_WORK_CITY` | Mật độ dân cư chuẩn hóa của vùng, điểm đánh giá vùng/thành phố ($1, 2, 3$) và $6$ cờ kiểm tra sự sai khác giữa địa chỉ hộ khẩu, địa chỉ cư trú thực tế và địa chỉ nơi làm việc |
| **5. Kênh liên lạc** | $7$ | `FLAG_MOBIL`, `FLAG_EMP_PHONE`, `FLAG_WORK_PHONE`, `FLAG_CONT_MOBILE`, `FLAG_PHONE`, `FLAG_EMAIL`, `DAYS_LAST_PHONE_CHANGE` | Các cờ xác nhận cung cấp điện thoại di động, điện thoại cơ quan, điện thoại cố định, email và số ngày kể từ lần đổi điện thoại gần nhất |
| **6. Điểm tham chiếu bên ngoài** | $3$ | `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` | Ba chỉ số điểm tín dụng chuẩn hóa trong khoảng $[0, 1]$ thu thập từ các nguồn dữ liệu độc lập bên ngoài |
| **7. Hiện trạng kiến trúc tòa nhà nơi cư trú** | $47$ | $14$ chỉ số kỹ thuật $\times 3$ hậu tố thống kê (`_AVG`, `_MODE`, `_MEDI`): `APARTMENTS_*`, `BASEMENTAREA_*`, `YEARS_BEGINEXPLUATATION_*`, `YEARS_BUILD_*`, `COMMONAREA_*`, `ELEVATORS_*`, `ENTRANCES_*`, `FLOORSMAX_*`, `FLOORSMIN_*`, `LANDAREA_*`, `LIVINGAPARTMENTS_*`, `LIVINGAREA_*`, `NONLIVINGAPARTMENTS_*`, `NONLIVINGAREA_*` ($42$ cột); cùng $5$ cột mô tả: `FONDKAPREMONT_MODE`, `HOUSETYPE_MODE`, `TOTALAREA_MODE`, `WALLSMATERIAL_MODE`, `EMERGENCYSTATE_MODE` | Quy mô căn hộ, diện tích tầng hầm, năm vận hành/xây dựng, khu vực chung, số thang máy, số lối vào, số tầng tối đa/tối thiểu, diện tích sinh hoạt, vật liệu tường, loại nhà và tình trạng khẩn cấp của tòa nhà |
| **8. Mạng lưới xã hội xung quanh** | $4$ | `OBS_30_CNT_SOCIAL_CIRCLE`, `DEF_30_CNT_SOCIAL_CIRCLE`, `OBS_60_CNT_SOCIAL_CIRCLE`, `DEF_60_CNT_SOCIAL_CIRCLE` | Số mối quan hệ xã hội quanh khách hàng có quan sát và số trường hợp phát sinh quá hạn $30$ ngày / $60$ ngày |
| **9. Hồ sơ chứng từ đính kèm** | $20$ | `FLAG_DOCUMENT_2`, `FLAG_DOCUMENT_3`, ..., `FLAG_DOCUMENT_21` | Hai mươi cờ nhị phân ghi nhận khách hàng có nộp từng loại chứng từ cụ thể hay không |
| **10. Tần suất tra cứu Credit Bureau** | $6$ | `AMT_REQ_CREDIT_BUREAU_HOUR`, `AMT_REQ_CREDIT_BUREAU_DAY`, `AMT_REQ_CREDIT_BUREAU_WEEK`, `AMT_REQ_CREDIT_BUREAU_MON`, `AMT_REQ_CREDIT_BUREAU_QRT`, `AMT_REQ_CREDIT_BUREAU_YEAR` | Số lượt tra cứu thông tin khách hàng trên Trung tâm tín dụng trong $1$ giờ, $1$ ngày, $1$ tuần, $1$ tháng, $1$ quý và $1$ năm trước ngày nộp hồ sơ |

---

### A.3. Danh mục toàn bộ $41$ đặc trưng kiến tạo mới và tổng hợp đa bảng trên Home Credit

Trong notebook `02b_HomeCredit_Preprocessing.ipynb`, hai cột ngày âm gốc (`DAYS_BIRTH`, `DAYS_EMPLOYED`) trên $120$ đặc trưng gốc được thay thế bởi $6$ biến kiến tạo trên bảng chính, cộng thêm $29$ biến tổng hợp hành vi từ $6$ bảng lịch sử và $6$ biến cờ hiện diện dữ liệu ($120 - 2 + 41 = 159$ đặc trưng trong `features.csv.gz`). Toàn bộ $41$ đặc trưng mới được định nghĩa tường minh tại Bảng A.3.

**Bảng A.3.** Định nghĩa toàn bộ $41$ đặc trưng kiến tạo và tổng hợp lịch sử đa bảng của *Home Credit Default Risk*

| Nguồn bảng & Điều kiện lọc thời gian | Tên đặc trưng kiến tạo | Công thức / Quy tắc tổng hợp theo `SK_ID_CURR` |
|---|---|---|
| **Bảng chính `application`** | `age_years` | $-\text{DAYS\_BIRTH} / 365{,}25$ (tuổi tính theo năm dương) |
| | `employment_years` | $-\text{DAYS\_EMPLOYED} / 365{,}25$ (chỉ tính khi `DAYS_EMPLOYED <= 0`, mã `365243` đưa về `NaN`) |
| | `credit_income_ratio` | `AMT_CREDIT / AMT_INCOME_TOTAL` (khi thu nhập $> 0$) |
| | `annuity_income_ratio` | `AMT_ANNUITY / AMT_INCOME_TOTAL` (khi thu nhập $> 0$) |
| | `credit_goods_ratio` | `AMT_CREDIT / AMT_GOODS_PRICE` (khi giá hàng hóa $> 0$) |
| | `income_per_family_member` | `AMT_INCOME_TOTAL / CNT_FAM_MEMBERS` (khi số thành viên $> 0$) |
| **`bureau.csv`**<br/>(`DAYS_CREDIT < 0` & `DAYS_CREDIT_UPDATE <= 0`) | `bureau_loans` | Tổng số khoản vay lịch sử tại các tổ chức khác (điền $0$ sau khi tách cờ `_available`) |
| | `bureau_active_loans` | Số khoản vay có trạng thái `CREDIT_ACTIVE == "Active"` |
| | `bureau_days_overdue_max` | Giá trị lớn nhất của `CREDIT_DAY_OVERDUE` |
| | `bureau_AMT_CREDIT_SUM` | Tổng hạn mức tín dụng các khoản vay tại Bureau |
| | `bureau_AMT_CREDIT_SUM_DEBT` | Tổng dư nợ hiện tại của các khoản vay tại Bureau |
| | `bureau_AMT_CREDIT_SUM_OVERDUE` | Tổng số tiền đang quá hạn tại Bureau |
| | `bureau_debt_to_credit` | Tỷ số `bureau_AMT_CREDIT_SUM_DEBT / bureau_AMT_CREDIT_SUM` |
| **`bureau_balance.csv`**<br/>(`MONTHS_BALANCE < 0`, `STATUS` $\in \{0..5, \text{C}\}$) | `bureau_balance_months` | Tổng số tháng có bản ghi theo dõi hợp lệ (điền $0$ sau khi tách cờ) |
| | `bureau_balance_late_months` | Tổng số tháng phát sinh trễ hạn (`STATUS` $\in \{1, 2, 3, 4, 5\}$) |
| | `bureau_balance_late_rate` | Tỷ số `bureau_balance_late_months / bureau_balance_months` |
| **`previous_application.csv`**<br/>(`DAYS_DECISION < 0`) | `previous_applications` | Tổng số đơn từng đăng ký vay trước đây tại Home Credit (điền $0$ sau khi tách cờ) |
| | `previous_approved` | Số đơn đăng ký cũ được phê duyệt (`NAME_CONTRACT_STATUS == "Approved"`) |
| | `previous_refused` | Số đơn đăng ký cũ bị từ chối (`NAME_CONTRACT_STATUS == "Refused"`) |
| | `previous_refused_rate` | Tỷ số `previous_refused / previous_applications` |
| **`installments_payments.csv`**<br/>(`DAYS_ENTRY_PAYMENT < 0` & `DAYS_INSTALMENT < 0`) | `installments_payment_rows` | Tổng số kỳ trả góp lịch sử (điền $0$ sau khi tách cờ) |
| | `installments_late_rows` | Số kỳ thanh toán trễ hạn ($\text{DPD} = \text{DAYS\_ENTRY\_PAYMENT} - \text{DAYS\_INSTALMENT} > 0$) |
| | `installments_days_late_max` | Số ngày trả chậm cực đại trong các kỳ trả góp cũ |
| | `installments_late_rate` | Tỷ số `installments_late_rows / installments_payment_rows` |
| **`POS_CASH_balance.csv`**<br/>(`MONTHS_BALANCE < 0`) | `pos_months` | Tổng số tháng quan sát hợp đồng POS / tiền mặt cũ (điền $0$ sau khi tách cờ) |
| | `pos_late_months` | Số tháng phát sinh ngày quá hạn (`SK_DPD > 0`) |
| | `pos_days_late_max` | Giá trị `SK_DPD` lớn nhất trên hợp đồng POS / tiền mặt |
| | `pos_late_rate` | Tỷ số `pos_late_months / pos_months` |
| **`credit_card_balance.csv`**<br/>(`MONTHS_BALANCE < 0`) | `card_months` | Tổng số tháng có sao kê thẻ tín dụng cũ (điền $0$ sau khi tách cờ) |
| | `card_late_months` | Số tháng sao kê thẻ có `SK_DPD > 0` |
| | `card_days_late_max` | Số ngày quá hạn thẻ lớn nhất |
| | `card_balance_sum` | Tổng dư nợ thẻ cộng dồn qua các tháng sao kê |
| | `card_limit_sum` | Tổng hạn mức thẻ thực tế cộng dồn qua các tháng sao kê |
| | `card_utilization` | Tỷ số sử dụng hạn mức thẻ `card_balance_sum / card_limit_sum` |
| | `card_late_rate` | Tỷ số tháng quá hạn thẻ `card_late_months / card_months` |
| **Nhóm $6$ cờ hiện diện lịch sử** | `bureau_loans_available`, `bureau_balance_months_available`, `previous_applications_available`, `installments_payment_rows_available`, `pos_months_available`, `card_months_available` | Nhận giá trị $1$ nếu khách hàng có ít nhất một bản ghi hợp lệ tại bảng lịch sử tương ứng trước ngày nộp hồ sơ, ngược lại bằng $0$ |

---

## Phụ lục B. Xếp hạng Information Value (IV) và danh mục biến Bảng điểm Scorecard

Bảng B.1 tổng hợp toàn bộ $12$ giá trị $\text{IV}$ tham chiếu trên tập `Train` của *Give Me Some Credit* và Top $15$ đặc trưng có $\text{IV}$ cao nhất trong $159$ biến của *Home Credit Default Risk* (trích từ `data/processed/*/iv.csv`). Bảng B.2 ghi lại danh sách chính xác các đặc trưng được giữ lại trong bảng điểm cuối cùng và các đặc trưng bị loại qua bước kiểm định nhất quán dấu âm theo `models/scorecard/*_registry.json`.

**Bảng B.1.** Thống kê chỉ số $\text{IV}$ trên tập `Train` của toàn bộ $12$ biến GMSC và Top $15$ biến Home Credit

| Hạng | Give Me Some Credit (`12` biến) | $\text{IV}_{\text{train}}$ | Home Credit Default Risk (Top `15 / 159` biến) | $\text{IV}_{\text{train}}$ |
|:---:|---|---:|---|---:|
| 1 | `late_count_total` | $1{,}4909$ | `EXT_SOURCE_3` | $0{,}3350$ |
| 2 | `credit_utilization` | $1{,}1281$ | `EXT_SOURCE_2` | $0{,}2985$ |
| 3 | `NumberOfTimes90DaysLate` | $0{,}9223$ | `EXT_SOURCE_1` | $0{,}1550$ |
| 4 | `NumberOfTime30-59DaysPastDueNotWorse` | $0{,}7595$ | `employment_years` | $0{,}1108$ |
| 5 | `NumberOfTime60-89DaysPastDueNotWorse` | $0{,}6153$ | `bureau_debt_to_credit` | $0{,}1039$ |
| 6 | `age` | $0{,}2580$ | `AMT_GOODS_PRICE` | $0{,}0940$ |
| 7 | `dti_proxy` | $0{,}0863$ | `age_years` | $0{,}0872$ |
| 8 | `MonthlyIncome` | $0{,}0704$ | `OCCUPATION_TYPE` | $0{,}0833$ |
| 9 | `NumberOfOpenCreditLinesAndLoans` | $0{,}0631$ | `credit_goods_ratio` | $0{,}0726$ |
| 10 | `NumberRealEstateLoansOrLines` | $0{,}0624$ | `previous_refused_rate` | $0{,}0679$ |
| 11 | `NumberOfDependents` | $0{,}0398$ | `ORGANIZATION_TYPE` | $0{,}0666$ |
| 12 | `late_special_code` | $0{,}0395$ | `bureau_active_loans` | $0{,}0626$ |
| 13 | — | — | `installments_late_rate` | $0{,}0614$ |
| 14 | — | — | `card_utilization` | $0{,}0609$ |
| 15 | — | — | `NAME_INCOME_TYPE` | $0{,}0558$ |

**Bảng B.2.** Cấu hình bảng điểm Credit Scorecard và danh sách đặc trưng được chọn trên hai bộ dữ liệu (`03a`)

| Hạng mục cấu hình | Give Me Some Credit | Home Credit Default Risk |
|---|---|---|
| Siêu tham số chọn qua `5-Fold CV` | `iv_threshold = 0.08`, `C = 0.01`, `penalty = 'l1'`, `class_weight = 'balanced'` | `iv_threshold = 0.03`, `C = 0.01`, `penalty = 'l1'`, `class_weight = 'balanced'` |
| Hằng số thang điểm (`Base / Odds / PDO`) | $600$ điểm / $50 : 1$ / $20$ điểm (`base_points` $= 486{,}99$) | $600$ điểm / $50 : 1$ / $20$ điểm (`base_points` $= 487{,}21$) |
| Bộ hiệu chỉnh & Ngưỡng chi phí $5 : 1$ | `Isotonic Regression` ; $\tau^* = 0{,}1720$ | `Sigmoid (Platt)` ; $\tau^* = 0{,}1550$ |
| Danh sách đặc trưng được giữ lại ($w_j < 0$) | **$6$ biến:** `late_count_total`, `credit_utilization`, `NumberOfTimes90DaysLate`, `NumberOfTime60-89DaysPastDueNotWorse`, `age`, `dti_proxy` | **$18$ biến:** `EXT_SOURCE_3`, `EXT_SOURCE_2`, `EXT_SOURCE_1`, `employment_years`, `bureau_debt_to_credit`, `OCCUPATION_TYPE`, `previous_refused_rate`, `bureau_active_loans`, `card_utilization`, `installments_late_rate`, `credit_goods_ratio`, `ORGANIZATION_TYPE`, `REGION_RATING_CLIENT_W_CITY`, `NAME_EDUCATION_TYPE`, `DAYS_LAST_PHONE_CHANGE`, `CODE_GENDER`, `FLOORSMAX_MEDI`, `DAYS_ID_PUBLISH` |
| Đặc trưng bị loại do đảo dấu ($w_j \ge 0$) | Không có ($0$ biến) | **$7$ biến:** `age_years`, `bureau_AMT_CREDIT_SUM_DEBT`, `AMT_GOODS_PRICE`, `FLAG_EMP_PHONE`, `REG_CITY_NOT_WORK_CITY`, `NAME_INCOME_TYPE`, `installments_days_late_max` |

---

## Phụ lục C. Trích đoạn mã nguồn cốt lõi của quy trình thực nghiệm

### C.1. Thuật toán gộp giỏ lặp đảm bảo tính đơn điệu trong Fold-safe WoE (`03a`)

```python
def _merge_numeric_cuts(self, values, y, cuts):
    cuts = np.asarray(cuts, dtype=float).copy()
    minimum = max(50, int(math.ceil(self.min_bin_share * len(values))))
    while len(cuts) > 1:
        good, bad = self._numeric_bin_counts(values, y, cuts)
        total = good + bad
        weak = np.flatnonzero(
            (total < minimum) | (good < self.min_good_bad) |
            (bad < self.min_good_bad))
        pg = (good + self.smoothing) / (good.sum() + self.smoothing * len(good))
        pb = (bad + self.smoothing) / (bad.sum() + self.smoothing * len(bad))
        woe = np.log(pg / pb)
        diff = np.diff(woe)
        monotonic = bool((diff >= -1e-12).all() or (diff <= 1e-12).all())
        if len(weak) == 0 and (monotonic or not self.enforce_monotonic):
            break
        if len(weak):
            index = int(weak[np.argmin(total[weak])])
            if index == 0:
                boundary = 0
            elif index == len(total) - 1:
                boundary = index - 1
            else:
                left = abs(woe[index] - woe[index - 1])
                right = abs(woe[index] - woe[index + 1])
                boundary = index - 1 if left <= right else index
        else:
            boundary = int(np.argmin(np.abs(diff)))
        cuts = np.delete(cuts, boundary)
    return cuts
```

### C.2. Khử độ lệch log-odds tiên nghiệm và suy luận xác suất LightGBM có trọng số lớp (`03b`)

```python
def compute_prior_log_odds_shift(y_train, sample_weight):
    y_arr = np.asarray(y_train, dtype=int)
    w_arr = np.asarray(sample_weight, dtype=float)
    w_pos = float(w_arr[y_arr == 1].mean())
    w_neg = float(w_arr[y_arr == 0].mean())
    return float(np.log(w_pos / w_neg)), {"0": w_neg, "1": w_pos}

def predict_proba(booster, X, num_iteration, prior_log_odds_shift=0.0):
    """Khôi phục xác suất vỡ nợ trên phân bố thực từ biên raw log-odds."""
    raw_margin = booster.predict(X, raw_score=True, num_iteration=num_iteration)
    return expit(np.asarray(raw_margin, dtype=float) - float(prior_log_odds_shift))
```

### C.3. Chia tách ba phân vùng Validation độc lập cho Dừng sớm, Hiệu chỉnh Platt và Ngưỡng chi phí (`05`)

```python
indices = np.arange(len(y_val))
stop_idx, remainder = train_test_split(
    indices, test_size=2/3, stratify=y_val, random_state=SEED
)
cal_idx, threshold_idx = train_test_split(
    remainder, test_size=0.5, stratify=y_val.iloc[remainder], random_state=SEED
)
assert not (
    set(stop_idx) & set(cal_idx)
    or set(stop_idx) & set(threshold_idx)
    or set(cal_idx) & set(threshold_idx)
)
```

---

## Phụ lục D. Kho lưu trữ mã nguồn và hướng dẫn tái lập thực nghiệm

- **Kho lưu trữ GitHub chính thức của Nhóm 14:** `https://github.com/nhani05/credit-risk-prediction-ml-g14`
- **Cấu trúc các Jupyter Notebook thực nghiệm (chạy tuần tự từ thư mục gốc dự án):**

| Thứ tự | Tệp Notebook | Chức năng và đầu ra chính |
|:---:|---|---|
| `01` | `notebooks/01_EDA.ipynb` | Kiểm kê dữ liệu nguồn, tái tạo tập `Train` (`SEED = 42`) và xuất bộ biểu đồ EDA vào `reports/eda/figures/`. |
| `02a` | `notebooks/02a_GiveMeSomeCredit_Preprocessing.ipynb` | Chia tập `StratifiedGroupKFold`, làm sạch mã `96/98` và xuất `raw.csv`, `numeric.csv`, `woe.csv`, `sample_weight.csv` cho *Give Me Some Credit*. |
| `02b` | `notebooks/02b_HomeCredit_Preprocessing.ipynb` | Chia tập phân tầng, lọc thời gian âm tổng hợp $6$ bảng lịch sử và xuất `features.csv.gz`, `numeric.csv.gz`, `woe.csv.gz` cho *Home Credit*. |
| `02c` | `notebooks/02c_HomeCredit_Application_Only.ipynb` | Nhánh dự phòng chỉ xử lý bảng hồ sơ chính lưu riêng tại `data/processed/home_credit_application_only/`. |
| `03a` | `notebooks/03a_Logistic_WoE_Credit_Scorecard.ipynb` | Huấn luyện `5-Fold CV` mô hình Baseline `FoldSafeWOE + LogisticRegression`, hiệu chỉnh và quy đổi bảng điểm Credit Scorecard. |
| `03b` | `notebooks/03b-light-gbm.ipynb` | Tinh chỉnh siêu tham số, huấn luyện mô hình chính LightGBM có trọng số lớp + `prior_log_odds_shift` và đánh giá tập `Test`. |
| `05` | `notebooks/05_Advanced_XAI_Calibration_Fairness.ipynb` | Đối sánh LightGBM và TabNet sau hiệu chỉnh Platt, trích xuất đóng góp `TreeSHAP` cá thể và kiểm toán công bằng (`reports/advanced/`). |
| `07` | `notebooks/07_Dashboard_Export.ipynb` | Đóng gói kết quả tập `Test` thành các tệp mô-đun JS cục bộ tại `dashboard/data/` để mở trực tiếp giao diện `dashboard/index.html`. |

- **Lệnh cài đặt và thực thi tiêu chuẩn trên môi trường Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter nbconvert --to notebook --execute notebooks/01_EDA.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/02a_GiveMeSomeCredit_Preprocessing.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/02b_HomeCredit_Preprocessing.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/03a_Logistic_WoE_Credit_Scorecard.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/03b-light-gbm.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/05_Advanced_XAI_Calibration_Fairness.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/07_Dashboard_Export.ipynb --inplace
```

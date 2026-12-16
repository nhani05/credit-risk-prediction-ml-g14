# AGENTS.md — Hướng dẫn cộng tác

## Mục tiêu

Dự án học thuật (Nhóm 14, môn Học máy): xây dựng và so sánh mô hình đánh giá rủi ro tín dụng trên **ít nhất hai bộ dữ liệu**, phân tích kết quả và lỗi. Không dùng đầu ra để ra quyết định tín dụng thực tế.

## Cấu trúc

```text
notebooks/    # toàn bộ mã nguồn, chạy theo thứ tự 01 → 06
data/raw/     # dữ liệu nguồn (không commit)
data/processed/  # artifact .joblib (không commit)
models/       # mô hình, registry, scorecard (không commit mô hình .joblib)
reports/      # CSV, JSON, hình và report.md (không commit hình vẽ figures/)
requirements.txt
README.md
AGENTS.md
```

## Quy ước notebook

- **Mọi mã nguồn nằm trong notebooks.** Không tạo package `src/`, script `.py`, `main.py` hay test tự động.
- Logic dùng chung được lặp lại trong cell hoặc truyền qua artifact `.joblib`; không import giữa các notebook.
- Đường dẫn phải hoạt động khi mở notebook từ thư mục gốc hoặc `notebooks/` (dùng `Path.cwd()` và lùi về gốc nếu cần).
- Cố định `random_state = 42`; ghi rõ tham số quan trọng trong markdown hoặc registry.
- Notebook sau chỉ đọc artifact do notebook trước lưu; không tính lại từ dữ liệu thô nếu không cần.
- Không để output quá lớn trong notebook; biểu đồ lưu vào `reports/figures/`.

## Dữ liệu và ML

- Giữ hai bộ dữ liệu **riêng**; không gộp nhãn/đặc trưng khác định nghĩa.
- Chia stratified train/test trước khi fit mọi phép biến đổi học tham số; test chỉ dùng để đánh giá cuối.
- Imputer, winsorization, encoder, scaler, chọn đặc trưng, WoE/IV và ngưỡng chỉ fit trên train hoặc fold train.
- Resampling (SMOTE/undersampling) chỉ trên train; không thay đổi phân bố test.
- Không dùng test để chọn mô hình, tuning siêu tham số hoặc chọn ngưỡng.
- Với mất cân bằng, báo cáo Recall, Precision, F1, ROC-AUC, PR-AUC, Gini, KS và confusion matrix; giải thích chi phí FP/FN.
- Phân biệt dữ liệu thật với dữ liệu tổng hợp; ghi nguồn và giới hạn sử dụng.
- SHAP/LIME là công cụ giải thích, không phải bằng chứng nhân quả hoặc công bằng.

## Đầu ra và Git

- Không commit `data/raw`, `data/processed`, `models`, `reports/figures`, file CSV/JSON/MD sinh ra, credentials hoặc file môi trường.
- Chỉ commit notebook, `README.md`, `AGENTS.md`, `requirements.txt` và file `.gitkeep`.

## Kiểm tra trước khi gửi thay đổi

Chạy notebook liên quan từ trên xuống dưới, hoặc:

```bash
jupyter nbconvert --to notebook --execute notebooks/<ten>.ipynb --inplace
git diff --check
```

Nếu thiếu dependency hoặc dữ liệu (đặc biệt `cs-training.csv` của Kaggle), ghi rõ lệnh chưa chạy được và nguyên nhân; không mô tả kiểm tra chưa chạy là thành công.

## Git workflow

- Không commit trực tiếp lên `main`; tạo nhánh `feat/<ten>`, `fix/<ten>`, `docs/<ten>` hoặc `test/<ten>` từ `main` mới nhất.
- Commit theo Conventional Commits, ví dụ `docs: reorganize notebooks`.
- Mỗi PR nêu mục tiêu, thay đổi chính, kiểm tra đã chạy và giới hạn còn lại.
- Cần ít nhất một thành viên review trước khi merge; xử lý góp ý rồi kiểm tra lại.
- Không force-push nhánh dùng chung nếu chưa thống nhất; xóa nhánh sau khi merge nếu không cần giữ.

# Dự đoán nguy cơ rối loạn giấc ngủ: giảm chiều (PCA, LDA) và phân loại (Naive Bayes, Softmax)

Bài toán phân loại 4 lớp nhãn `sleep_disorder_risk` (Healthy, Mild, Moderate, Severe) trên bộ dữ liệu Sleep Health and Daily Performance. Nhóm thực hiện so sánh hai phương pháp giảm chiều (PCA, LDA) và hai mô hình phân loại (Naive Bayes, Softmax Logistic Regression).

## 1. Thông tin thành viên và phần việc

| STT | Họ và tên        | Vai trò       | Phần việc                                                                    |
| --- | ------------------- | -------------- | ------------------------------------------------------------------------------ |
| 1   | Nguyễn Đức Mạnh | Trưởng nhóm | Khám phá dữ liệu tổng quan, xử lý dữ liệu, giảm chiều PCA/LDA       |
| 2   | Đỗ Văn Phú      | Thành viên   | Thiết kế, huấn luyện và đánh giá mô hình Softmax Logistic Regression |
| 3   | Đặng Ngọc Minh   | Thành viên   | Thiết kế, huấn luyện và đánh giá mô hình Naive Bayes Classification  |

## 2. Hướng dẫn tải dữ liệu

**Nguồn:** Kaggle, [Sleep Health and Daily Performance Dataset](https://www.kaggle.com/datasets/mohankrishnathalla/sleep-health-and-daily-performance-dataset?select=sleep_health_dataset.csv)

**Link trực tiếp:** https://www.kaggle.com/datasets/mohankrishnathalla/sleep-health-and-daily-performance-dataset?select=sleep_health_dataset.csv

Cần dùng file `sleep_health_dataset.csv` (khoảng 100.000 dòng, 32 cột). Chọn một trong các cách sau:

**Cách 1: Tải thủ công**

1. Đăng nhập Kaggle và mở link ở trên.
2. Bấm **Download** (hoặc tải riêng file `sleep_health_dataset.csv`).
3. Giải nén (nếu có) và đặt file `sleep_health_dataset.csv` **cùng thư mục với file notebook**.

**Cách 2: Dùng Kaggle CLI**

```bash
pip install kaggle
kaggle datasets download -d mohankrishnathalla/sleep-health-and-daily-performance-dataset --unzip
```

**Lưu ý:**

> Notebook đọc dữ liệu bằng đường dẫn tương đối `SLEEP_HEALTH_PATH = "sleep_health_dataset.csv"` (cell cấu hình ở đầu notebook). Nếu để file ở chỗ khác, hãy sửa biến này.

## 3. Cách tổ chức thư mục

```
.
├── NguyenDucManh_30_sleepdisorderrisk.ipynb			# Notebook code (toàn bộ thực nghiệm)
├── sleep_health_dataset.csv                            # Dữ liệu (hướng dẫn tải trong mục 2)
├── NguyenDucManh_30_report.pdf							# Báo cáo
├── NguyenDucManh_30_presentation.pptx					# Slide thuyết trình
└── NguyenDucManh_30_readme.md							# File này
```

| Tệp                                         | Mô tả                                                                                                                               |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `NguyenDucManh_30_sleepdisorderrisk.ipynb` | Duy nhất một notebook chứa toàn bộ code: EDA, tiền xử lý, giảm chiều, phân loại, hiệu chỉnh siêu tham số, đánh giá |
| `sleep_health_dataset.csv`                 | Dữ liệu gốc từ Kaggle                                                                                                             |
| `NguyenDucManh_30_report.pdf`              | Báo cáo của nhóm                                                                                                                  |
| `NguyenDucManh_30_presentation.pptx`       | Slide thuyết trình                                                                                                                  |
| `NguyenDucManh_30_readme.md`               | Thông tin thành viên, cách tải dữ liệu, cấu trúc và kịch bản thực nghiệm                                                |

### Cách chạy

1. Cài các thư viện theo danh sách ở mục 4 (phần "Các thư viện cần tải"):
   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter
   ```
2. Đặt `sleep_health_dataset.csv` cùng thư mục với notebook
3. Mở notebook và chọn **Run All**. Các cell chạy từ đầu đến cuối, do không có cell nào có  thứ tự chạy khác biệt

Toàn bộ kết quả dùng `RANDOM_STATE = 42` .

## 4. Kịch bản thực nghiệm

### Các thư viện cần tải

Môi trường: Python 3.9 trở lên. Các thư viện cần cài:

| Thư viện   | Dùng cho                                                                              | Lệnh tải                   |
| ------------ | -------------------------------------------------------------------------------------- | ---------------------------- |
| numpy        | Tính toán số học, mảng                                                            | `pip install numpy`        |
| pandas       | Đọc CSV, xử lý và thống kê dữ liệu                                            | `pip install pandas`       |
| matplotlib   | Vẽ biểu đồ (heatmap, scatter, boxplot, ma trận nhầm lẫn)                        | `pip install matplotlib`   |
| scikit-learn | Tiền xử lý, PCA, LDA, Naive Bayes, Softmax, GridSearchCV, các chỉ số đánh giá | `pip install scikit-learn` |
| jupyter      | Chạy file notebook `.ipynb` (đã kèm IPython, cung cấp hàm `display`)         | `pip install jupyter`      |

Cài tất cả bằng một lệnh:

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Các phần của notebook

Notebook được chia thành các phần theo thứ tự sau:

| Phần                     | Nội dung                                                                                                                                      |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Thư viện và cấu hình | Import thư viện, khai báo đường dẫn dữ liệu, `RANDOM_STATE`, ngưỡng PCA giữ 95% phương sai, thứ tự nhãn                     |
| Hàm hỗ trợ             | Hàm EDA, hàm vẽ heatmap/scatter/boxplot, `LogSkew` và `build_pipeline`                                                                 |
| Tiền xử lý dữ liệu   | Mô tả dữ liệu, ma trận tương quan, xác định cột đặc trưng/nhãn, chia train/validation, log-transform cột lệch, chuẩn hoá    |
| Giảm chiều              | PCA và LDA: thống kê thành phần, trực quan hoá theo cặp, phương sai/khả năng phân biệt giải thích, so sánh hai phương pháp |
| Phân loại               | Chạy toàn bộ cấu hình thực nghiệm, hiệu chỉnh siêu tham số, ma trận nhầm lẫn, nhận xét                                         |
| Kết luận                | Tổng hợp kết quả, hạn chế và hướng phát triển                                                                                       |

### Thiết lập dữ liệu

- **Nhãn:** `sleep_disorder_risk` gồm 4 lớp có thứ tự và mất cân bằng (Healthy, Mild, Moderate, Severe).
- **Cột bị loại khỏi đặc trưng:** `person_id` (định danh), `cognitive_performance_score` và `felt_rested` (hai cột đầu ra còn lại, loại để tránh rò rỉ nhãn).
- **Đặc trưng:** 21 cột số và 7 cột phân loại (`gender`, `occupation`, `country`, `chronotype`, `mental_health_condition`, `season`, `day_type`). Sau one-hot có 64 chiều.
- **Chia dữ liệu:** chia phân tầng (stratified) theo nhãn, thực hiện trước mọi bước học từ dữ liệu.

### Pipeline xử lý

Mỗi mô hình là một `Pipeline` chỉ học (fit) từ tập train của chính lần chia đó, nhằm tránh rò rỉ dữ liệu:

`log(1+x) cho cột lệch` → `one-hot cột phân loại (tuỳ chọn)` → `chuẩn hoá StandardScaler` → `[PCA | LDA | không giảm chiều]` → `mô hình (Naive Bayes | Softmax)`

### Các yếu tố thay đổi trong thực nghiệm

| Yếu tố                      | Giá trị                                                                         |
| ----------------------------- | --------------------------------------------------------------------------------- |
| Mô hình                     | Naive Bayes (`GaussianNB`), Softmax Regression (`LogisticRegression`)         |
| Bộ đặc trưng              | Chỉ cột số (21) / Cột số + one-hot (64)                                      |
| Giảm chiều                  | Không giảm chiều / PCA (giữ 95% phương sai) / LDA (tối đa 3 thành phần) |
| Tỉ lệ chia train:validation | 4:1 (80/20), 7:3 (70/30), 6:4 (60/40)                                             |

Tổng cộng 2 × 2 × 3 × 3 = **36 cấu hình**. Tỉ lệ 4:1 là tỉ lệ chính (`MAIN_SPLIT`) dùng cho các bước phân tích sâu bên dưới.

### Hiệu chỉnh siêu tham số

- Dùng `GridSearchCV` với `StratifiedKFold` (3 fold), tiêu chí accuracy, chỉ chạy trên tập train của tỉ lệ 4:1 với bộ 64 đặc trưng.
- Softmax Regression: `C` ∈ {0.001, 0.01, 0.1, 1, 10, 100}.
- Naive Bayes: `var_smoothing` ∈ {1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1}.
- Tập validation không tham gia chọn tham số nên kết quả sau hiệu chỉnh là ước lượng khách quan.

### Chỉ số đánh giá

Accuracy, Precision, Recall, F1 (trung bình macro), chênh lệch accuracy train trừ validation (đánh giá overfit), ma trận nhầm lẫn chuẩn hoá theo hàng và recall từng lớp.

**Chi tiết phân tích và nhận xét xem trong notebook, báo cáo và slide.**

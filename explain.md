# 📘 Giải thích chi tiết dự án: Phân loại hoa Iris bằng Decision Tree

## 1. Tổng quan bài toán

### Bài toán là gì?
Phân loại hoa Iris là bài toán **phân loại (classification)** kinh điển trong Machine Learning. Cho trước **4 thông số đo lường** của một bông hoa, ta dự đoán nó thuộc **loại hoa nào** trong 3 loại:
- **Iris-setosa** 🌼
- **Iris-versicolor** 🌺
- **Iris-virginica** 🌷

### Dataset Iris
| Thông tin | Giá trị |
|-----------|---------|
| Nguồn | UCI Machine Learning Repository |
| Số mẫu | 150 (mỗi loại 50 mẫu) |
| Số đặc trưng | 4 |
| Số lớp (class) | 3 |

**4 đặc trưng (features):**
| Tên | Ý nghĩa |
|-----|---------|
| `sepal_length` | Chiều dài đài hoa (cm) |
| `sepal_width` | Chiều rộng đài hoa (cm) |
| `petal_length` | Chiều dài cánh hoa (cm) |
| `petal_width` | Chiều rộng cánh hoa (cm) |

---

## 2. Cấu trúc dự án

```
Iris_DecisionTree/
├── data/
│   └── iris.csv              # Dataset 150 mẫu, tải từ UCI
├── src/
│   ├── __init__.py            # Đánh dấu src là package
│   ├── load_data.py           # Đọc dữ liệu từ CSV hoặc sklearn
│   ├── preprocess.py          # Tiền xử lý dữ liệu (4 bước)
│   ├── entropy_gain.py        # Tính Entropy & Information Gain
│   ├── classifier.py          # DecisionTreeClassifier
│   ├── regressor.py           # DecisionTreeRegressor
│   └── evaluate.py            # Đánh giá mô hình
├── app.py                     # Giao diện web Streamlit
├── main.py                    # Chạy CLI (command line)
├── requirements.txt           # Thư viện cần cài
├── explain.md                 # File này
└── README.md                  # Hướng dẫn sử dụng
```

---

## 3. Pipeline xử lý (từng bước)

### Bước 1: Nạp dữ liệu (`load_data.py`)

**Có 2 cách nạp:**

| Cách | Hàm | Mô tả |
|------|-----|-------|
| File CSV | `load_from_csv()` | Đọc file `data/iris.csv` bằng `pd.read_csv()`. File UCI không có header nên tự thêm tên cột. |
| Sklearn | `load_from_sklearn()` | Dùng `sklearn.datasets.load_iris()`, tự có sẵn, không cần tải file. |

### Bước 2: Tiền xử lý dữ liệu (`preprocess.py`)

#### 2.1 Kiểm tra Missing Values (dữ liệu thiếu)
```python
missing = df.isnull().sum()  # Đếm số NaN trong mỗi cột
```
- **Mục đích**: Phát hiện ô trống / NaN / null
- **Cách xử lý**: Nếu có, thay bằng giá trị trung bình (`mean`) cho cột số
- **Kết quả thực tế**: Dataset Iris **không** có dữ liệu thiếu ✅

#### 2.2 Kiểm tra Duplicates (dữ liệu trùng lặp)
```python
n_duplicates = df.duplicated().sum()  # Đếm số dòng trùng
df = df.drop_duplicates()             # Xóa dòng trùng
```
- **Mục đích**: Dữ liệu trùng có thể gây bias cho mô hình
- **Kết quả thực tế**: Phát hiện **3 dòng trùng** → xóa → còn **147 mẫu**

#### 2.3 Thống kê mô tả (Describe)
```python
df.describe()  # count, mean, std, min, 25%, 50%, 75%, max
```
- **Mục đích**: Hiểu phân bố dữ liệu, phát hiện bất thường (outlier)

#### 2.4 Label Encoding (mã hóa nhãn)
```python
le = LabelEncoder()
df["species_encoded"] = le.fit_transform(df["species"])
```
- **Mục đích**: Máy tính không hiểu chữ, cần chuyển sang số
- **Mapping**: `Iris-setosa` → 0, `Iris-versicolor` → 1, `Iris-virginica` → 2

#### ⚠️ Tại sao KHÔNG cần Feature Scaling?

Decision Tree **không cần Feature Scaling** (StandardScaler, MinMaxScaler...) vì:
- Thuật toán chia dữ liệu theo **ngưỡng (threshold)**, ví dụ: `petal_width <= 0.75?`
- Quyết định chia chỉ dựa vào **thứ tự giá trị**, không dựa vào **khoảng cách**
- Dù sepal_length = 4-8 và petal_width = 0.1-2.5, cây vẫn chia đúng

**Cần Scaling:** KNN ✅, SVM ✅, Neural Network ✅ | **Không cần:** Decision Tree ❌, Random Forest ❌

### Bước 3: Tách dữ liệu (Train/Test Split)
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1/3.0, random_state=5)
```
- **2/3** dữ liệu train (98 mẫu), **1/3** test (49 mẫu)

---

## 4. Entropy & Information Gain (`entropy_gain.py`) ⭐

Đây là **lý thuyết cốt lõi** để hiểu cách Decision Tree chọn đặc trưng để chia.

### 4.1 Entropy (Độ hỗn loạn)

**Entropy** đo mức độ "hỗn loạn" hay "không chắc chắn" của tập dữ liệu.

**Công thức:**
```
H(S) = -Σ(pᵢ × log₂(pᵢ))
```
Trong đó `pᵢ` là tỉ lệ của lớp i trong tập S.

**Ví dụ tính tay với tập training (98 mẫu):**
- Iris-setosa: 35 mẫu → p₀ = 35/98 = 0.357
- Iris-versicolor: 30 mẫu → p₁ = 30/98 = 0.306
- Iris-virginica: 33 mẫu → p₂ = 33/98 = 0.337

```
H(S) = -(0.357 × log₂(0.357)) - (0.306 × log₂(0.306)) - (0.337 × log₂(0.337))
     = -(0.357 × (-1.486)) - (0.306 × (-1.708)) - (0.337 × (-1.570))
     = 0.531 + 0.523 + 0.529
     = 1.582
```

**Ý nghĩa giá trị Entropy:**

| Entropy | Ý nghĩa | Ví dụ |
|---------|---------|-------|
| **H = 0** | Hoàn toàn thuần (chỉ 1 lớp) | [A, A, A, A] |
| **H = 1** | Tạp nhất với 2 lớp (50/50) | [A, A, B, B] |
| **H = 1.585** | 3 lớp phân bố đều | [A, B, C] |

### 4.2 Gini Index (Chỉ số Gini)

**Gini** đo mức độ "tạp" (impurity) - **cách khác** để đo giống Entropy.

**Công thức:**
```
Gini(S) = 1 - Σ(pᵢ²)
```

**Ví dụ:**
```
Gini(S) = 1 - (0.357² + 0.306² + 0.337²)
        = 1 - (0.127 + 0.094 + 0.114)
        = 1 - 0.335
        = 0.665
```

| | Entropy | Gini |
|--|---------|------|
| Phạm vi | [0, log₂(n)] | [0, 1-1/n] |
| Tốc độ | Chậm hơn (dùng log₂) | Nhanh hơn (chỉ bình phương) |
| Sklearn mặc định | Không | ✅ Có |
| Kết quả | ~95% giống Gini | ~95% giống Entropy |

### 4.3 Information Gain (Độ lợi thông tin) ⭐

**Information Gain** = mức **giảm Entropy** khi chia tập S theo đặc trưng A.

**Công thức:**
```
IG(S, A) = H(S) - Σ(|Sᵥ|/|S| × H(Sᵥ))
```
- `H(S)`: Entropy trước khi chia
- `Sᵥ`: Tập con sau khi chia (nhánh trái/phải)
- `|Sᵥ|/|S|`: Trọng số (tỉ lệ mẫu trong nhánh)

**Ví dụ chi tiết: Chia theo `petal_length <= 2.45`:**

```
                      Tập S (98 mẫu)
                      H(S) = 1.582
                           |
                    petal_length <= 2.45 ?
                   /                      \
           Nhánh TRÁI                Nhánh PHẢI
           35 mẫu                    63 mẫu
           (toàn Setosa)            (Versicolor + Virginica)
           H = 0.000                H = 0.998
```

```
IG = H(S) - (|S_left|/|S| × H(S_left) + |S_right|/|S| × H(S_right))
   = 1.582 - (35/98 × 0.000 + 63/98 × 0.998)
   = 1.582 - (0 + 0.642)
   = 0.940
```

**→ Information Gain = 0.940** (rất cao vì Setosa tách biệt hoàn toàn!)

### 4.4 So sánh Information Gain của tất cả đặc trưng

Cây duyệt **tất cả đặc trưng** và **tất cả ngưỡng** có thể, chọn cái có IG cao nhất:

| Đặc trưng | Ngưỡng tốt nhất | Information Gain | Gini Gain | Kết luận |
|-----------|-----------------|-----------------|-----------|----------|
| **petal_length** | **2.45** | **0.9403** | **0.3446** | ⭐ **CHỌN** |
| petal_width | 0.80 | 0.9403 | 0.3446 | Ngang bằng |
| sepal_length | 5.75 | 0.6270 | 0.2268 | Kém hơn |
| sepal_width | 3.05 | 0.3680 | 0.1462 | Kém nhất |

**→ Cây chọn `petal_length <= 2.45` làm nút gốc** vì Information Gain cao nhất!

> **💡 Nhận xét**: `petal_length` và `petal_width` có IG bằng nhau (0.94) vì cả 2 đều tách Setosa ra hoàn hảo. Cây chọn cái nào tùy vào thứ tự duyệt.

### 4.5 Quá trình xây dựng cây

```
Nút gốc → chọn petal_length <= 2.45 (IG = 0.940)
├── Trái: 35 mẫu, toàn Setosa → NÚT LÁ: Iris-setosa ✅
└── Phải: 63 mẫu → tiếp tục chia
    Tính lại IG cho 63 mẫu còn lại...
    → chọn petal_width <= 1.75 (IG cao nhất trong nhánh)
    ├── Trái: chủ yếu Versicolor → NÚT LÁ: Iris-versicolor
    └── Phải: chủ yếu Virginica → NÚT LÁ: Iris-virginica
```

---

## 5. Huấn luyện mô hình

### 5.1 DecisionTreeClassifier (Gini)
```python
clf_gini = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=5, random_state=100)
clf_gini.fit(X_train, y_train)
```
- Dùng **Gini Index** để chọn điểm chia → chọn đặc trưng giảm Gini nhiều nhất

### 5.2 DecisionTreeClassifier (Entropy)
```python
clf_entropy = DecisionTreeClassifier(criterion="entropy", max_depth=3, min_samples_leaf=5, random_state=100)
clf_entropy.fit(X_train, y_train)
```
- Dùng **Information Gain** (dựa trên Entropy) để chọn điểm chia

### 5.3 DecisionTreeRegressor
```python
reg = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=100)
reg.fit(X_train, y_train)
```
- Dùng **MSE** (Mean Squared Error) → giá trị dự đoán tại lá = trung bình
- Kết quả cần **làm tròn** và **clip(0, 2)** để chuyển sang nhãn lớp

**So sánh 3 mô hình:**

| | Classifier (Gini) | Classifier (Entropy) | Regressor |
|--|-----------|-----------|----|
| Tiêu chí chia | Gini Index | Information Gain | MSE |
| Đầu ra | Nhãn lớp | Nhãn lớp | Số thực → làm tròn |
| Sklearn mặc định | ✅ | Không | - |

---

## 6. Đánh giá mô hình

### Kết quả so sánh

| Mô hình | Accuracy | Ghi chú |
|---------|----------|---------|
| **Classifier (Gini)** | 89.80% | Mặc định, nhanh |
| **Classifier (Entropy)** | 89.80% | Dùng Information Gain |
| **Regressor** | 89.80% | Cần làm tròn kết quả |

> **💡 Nhận xét**: Cả 3 mô hình có accuracy giống nhau trên dataset Iris. Điều này phổ biến khi dataset nhỏ và phân bố rõ ràng.

### Confusion Matrix
```
                    Dự đoán
                Setosa  Versicolor  Virginica
Thực tế:
  Setosa          13        0          0
  Versicolor       0       17          3
  Virginica        0        2         14
```
- Iris-setosa phân loại **hoàn hảo** (100%)
- Nhầm lẫn chủ yếu giữa Versicolor và Virginica

### Classification Report
| Chỉ số | Ý nghĩa | Công thức |
|--------|---------|-----------|
| **Precision** | Dự đoán là A, bao nhiêu đúng? | TP / (TP + FP) |
| **Recall** | Tổng A thực tế, phát hiện bao nhiêu? | TP / (TP + FN) |
| **F1-Score** | Trung bình hài hòa P và R | 2×(P×R)/(P+R) |

---

## 7. Các file source code

### `src/entropy_gain.py` ⭐ (MỚI)
| Hàm | Mô tả |
|-----|-------|
| `calculate_entropy(y)` | Tính Entropy: H(S) = -Σ(pᵢ × log₂(pᵢ)) |
| `calculate_gini(y)` | Tính Gini: G(S) = 1 - Σ(pᵢ²) |
| `calculate_information_gain(X, y, feature, threshold)` | Tính IG khi chia theo đặc trưng tại ngưỡng |
| `find_best_split(X, y)` | Tìm đặc trưng + ngưỡng có IG cao nhất |
| `print_entropy_gain_analysis(X, y)` | In phân tích Entropy & IG cho từng đặc trưng |

### `src/preprocess.py`
| Hàm | Mô tả |
|-----|-------|
| `check_missing_values(df)` | Kiểm tra NaN, thay bằng mean |
| `check_duplicates(df)` | Kiểm tra trùng lặp, xóa nếu có |
| `describe_data(df)` | In thống kê mô tả |
| `encode_labels(df)` | LabelEncoder: chuỗi → số |
| `full_preprocess(df)` | Gọi lần lượt bước 1-4 |

### `src/classifier.py` & `src/regressor.py`
| Hàm | Mô tả |
|-----|-------|
| `build_classifier/regressor(X, y, ...)` | Tạo và train mô hình |
| `predict(model, X_test)` | Dự đoán tập test |
| `predict_single(model, sample)` | Dự đoán 1 mẫu |

### `app.py` (Giao diện Streamlit)
- **Bước 1**: Hiển thị dữ liệu gốc
- **Bước 2**: Tiền xử lý (Missing, Duplicates, Thống kê, Encoding)
- **Trực quan hóa**: Scatter, Box, Histogram (Plotly)
- **Bước 3**: Tách train/test
- **Bước 4**: Phân tích Entropy & Information Gain + biểu đồ so sánh
- **Bước 5**: Huấn luyện 3 mô hình (Gini vs Entropy vs Regressor)
- **So sánh**: Bảng + biểu đồ accuracy
- **Dự đoán**: Nhập 4 giá trị → kết quả từ cả 3 mô hình

---

## 8. Thư viện sử dụng

| Thư viện | Mục đích |
|----------|----------|
| `pandas` | Đọc CSV, xử lý dữ liệu dạng bảng |
| `numpy` | Tính toán mảng số, log2, làm tròn |
| `scikit-learn` | Decision Tree, train/test split, metrics, encoder |
| `streamlit` | Tạo giao diện web tương tác |
| `plotly` | Vẽ biểu đồ tương tác |

---

## 9. Cách chạy

### CLI:
```bash
pip install -r requirements.txt
python main.py
```

### Giao diện web:
```bash
python -m streamlit run app.py
```
Mở trình duyệt tại: `http://localhost:8501`

---

## 10. Giải thích thuật ngữ

| Thuật ngữ | Tiếng Việt | Giải thích |
|-----------|------------|------------|
| **Decision Tree** | Cây quyết định | Thuật toán chia dữ liệu theo điều kiện if-else |
| **Entropy** | Độ hỗn loạn | Đo mức không chắc chắn. H=0 → thuần, H cao → tạp |
| **Information Gain** | Độ lợi thông tin | Mức giảm Entropy khi chia. IG càng cao → chia càng tốt |
| **Gini Index** | Chỉ số Gini | Đo impurity. Gini=0 → thuần. Tương tự Entropy nhưng nhanh hơn |
| **Feature** | Đặc trưng | Thuộc tính đầu vào (sepal_length, ...) |
| **Label / Target** | Nhãn | Kết quả cần dự đoán (loài hoa) |
| **Training set** | Tập huấn luyện | Phần dữ liệu dùng để "dạy" mô hình |
| **Testing set** | Tập kiểm tra | Phần dữ liệu dùng để đánh giá |
| **Overfitting** | Quá khớp | Mô hình "thuộc bài" train nhưng kém trên test |
| **Label Encoding** | Mã hóa nhãn | Chuyển nhãn chuỗi → số |
| **Confusion Matrix** | Ma trận nhầm lẫn | Bảng so sánh thực tế vs dự đoán |
| **Precision** | Độ chính xác | Dự đoán A, bao nhiêu đúng? |
| **Recall** | Độ phủ | Tổng A thực tế, phát hiện bao nhiêu? |
| **F1-Score** | Điểm F1 | Trung bình hài hòa P và R |
| **Threshold** | Ngưỡng | Giá trị để chia tại mỗi nút cây |

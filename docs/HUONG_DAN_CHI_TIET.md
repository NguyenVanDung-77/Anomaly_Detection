# Hướng Dẫn Chi Tiết: Phát Hiện Gian Lận Thẻ Tín Dụng bằng Isolation Forest

> Tài liệu này giải thích chi tiết project thực nghiệm tái tạo bài báo **"Enhancing Financial Security Based on Machine Learning Techniques for Anomaly Detection in Fraud Transactions"** (Mani Gopalsamy, 2025).

---

## 1. Bài Toán Cần Giải Quyết

### 1.1. Vấn đề thực tế

Trong lĩnh vực tài chính, **gian lận thẻ tín dụng** (credit card fraud) là một mối đe dọa nghiêm trọng. Mỗi ngày có hàng triệu giao dịch xảy ra, và trong đó có một tỷ lệ rất nhỏ (khoảng 0.17%) là giao dịch gian lận. Việc phát hiện chúng giống như **tìm kim trong đống cỏ** — số lượng giao dịch bình thường áp đảo so với giao dịch gian lận.

### 1.2. Thách thức kỹ thuật

- **Mất cân bằng lớp (Class Imbalance)**: Trong 284,807 giao dịch, chỉ có 492 giao dịch gian lận (~0.17%). Nếu mô hình đoán tất cả là "bình thường", nó vẫn đúng 99.83% — nhưng bỏ sót toàn bộ gian lận.
- **Dữ liệu ẩn danh**: Các đặc trưng V1-V28 đã được biến đổi qua PCA (Principal Component Analysis) để bảo mật, nên không biết ý nghĩa cụ thể của từng feature.
- **Tốc độ và độ chính xác**: Cần phát hiện gian lận nhanh và chính xác, tránh báo nhầm (false alarm) gây phiền cho khách hàng.

### 1.3. Mục tiêu

Sử dụng thuật toán **Isolation Forest (iForest)** — một phương pháp phát hiện bất thường (anomaly detection) — để phân biệt giao dịch gian lận và giao dịch hợp lệ với độ chính xác cao nhất.

---

## 2. Chúng Ta Có Gì?

### 2.1. Dataset: Credit Card Fraud (CCF)

| Thông tin | Giá trị |
|---|---|
| **Tổng giao dịch** | 284,807 |
| **Giao dịch hợp lệ** | 284,315 (99.83%) |
| **Giao dịch gian lận** | 492 (0.17%) |
| **Số features** | 31 |

**Chi tiết features:**

| Feature | Mô tả |
|---|---|
| `V1` → `V28` | 28 đặc trưng đã qua PCA, không công khai ý nghĩa (bảo mật) |
| `Time` | Thời gian (giây) kể từ giao dịch đầu tiên |
| `Amount` | Số tiền giao dịch |
| `Class` | Nhãn: 0 = Hợp lệ, 1 = Gian lận |

### 2.2. Công cụ và thư viện

| Thư viện | Vai trò |
|---|---|
| **pandas** | Đọc và xử lý dữ liệu dạng bảng |
| **numpy** | Tính toán số học |
| **scikit-learn** | Thuật toán ML (Isolation Forest, AdaBoost, Random Forest), metrics đánh giá |
| **imbalanced-learn** | Random Under-Sampling để cân bằng dữ liệu |
| **matplotlib + seaborn** | Vẽ biểu đồ trực quan |

---

## 3. Phương Pháp Giải Quyết

### 3.1. Pipeline tổng thể

```
Dataset (284,807 rows)
    ↓
[1] Tiền xử lý dữ liệu
    ├── Phân tích khám phá (EDA)
    ├── Xử lý outlier (IQR method)
    └── Cân bằng dữ liệu (Random Under-Sampling → 492 mỗi class = 984 tổng)
    ↓
[2] Chia dữ liệu
    └── 70% train / 30% test (688 train, 296 test)
    ↓
[3] Huấn luyện mô hình
    ├── Isolation Forest (mô hình chính)
    ├── AdaBoost (so sánh)
    └── RF + AdaBoost (so sánh)
    ↓
[4] Đánh giá
    └── Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix
    ↓
[5] Trực quan hóa
    └── 8 biểu đồ theo bài báo
```

### 3.2. Giải thích từng bước chi tiết

#### Bước 1: Xử lý Outlier (IQR Method)

**Tại sao?** Giá trị cực đoan (outlier) có thể làm mô hình học sai.

**Cách làm:** Dùng phương pháp IQR (Interquartile Range):
- Tính Q1 (phân vị 25%) và Q3 (phân vị 75%)
- IQR = Q3 - Q1
- Giới hạn dưới = Q1 - 1.5 × IQR
- Giới hạn trên = Q3 + 1.5 × IQR
- Các giá trị vượt ngoài giới hạn bị "cắt" (clip) về giới hạn

```python
# Trích từ data_preprocessing.py
for col in features_to_cap:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower=lower, upper=upper)
```

> **Lưu ý quan trọng:** Trong project này, iForest KHÔNG dùng outlier capping vì bản chất iForest là phát hiện bất thường — nếu cắt outlier thì giao dịch gian lận sẽ bị "làm phẳng" giống giao dịch bình thường, khiến iForest khó phân biệt hơn.

#### Bước 2: Random Under-Sampling

**Tại sao?** Dữ liệu mất cân bằng nghiêm trọng (99.83% vs 0.17%). Nếu không xử lý, mô hình sẽ thiên về dự đoán "hợp lệ" vì class này chiếm đa số.

**Cách làm:** Giảm số lượng class đa số (Valid) xuống bằng class thiểu số (Fraud):
- Trước: 284,315 Valid + 492 Fraud
- Sau: **492 Valid + 492 Fraud = 984 tổng**

```python
# Trích từ data_preprocessing.py
from imblearn.under_sampling import RandomUnderSampler

rus = RandomUnderSampler(random_state=42)
X_resampled, y_resampled = rus.fit_resample(X, y)
# Kết quả: 492 mẫu mỗi class
```

#### Bước 3: Chia Train/Test (70/30)

Chia dữ liệu đã cân bằng (984 mẫu) thành:
- **Train**: 688 mẫu (344 mỗi class) — dùng để huấn luyện
- **Test**: 296 mẫu (148 mỗi class) — dùng để đánh giá

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=77, stratify=y
)
```

`stratify=y` đảm bảo tỷ lệ fraud/non-fraud được giữ nguyên ở cả train và test.

#### Bước 4: Huấn luyện Isolation Forest

**Isolation Forest là gì?**

Isolation Forest là thuật toán phát hiện bất thường (anomaly detection). Ý tưởng cốt lõi:

> *Điểm bất thường (anomaly) dễ bị "cô lập" hơn điểm bình thường.*

Hãy tưởng tượng bạn chọn ngẫu nhiên một feature và một giá trị chia (split). Giao dịch gian lận — vì có giá trị "lạ" — sẽ bị tách ra nhanh hơn (cần ít lần chia hơn). Giao dịch bình thường nằm trong đám đông nên cần nhiều lần chia hơn mới bị cô lập.

```
         [Root]
         /    \
       V10 < 2.5?
       /        \
    [fraud!]    V22 < -1.3?    ← Fraud bị cô lập chỉ sau 1 split
     (ít split)  /        \
              [...]      [normal]  ← Normal cần nhiều split hơn
```

**Cách huấn luyện (Semi-supervised):**

iForest được train **chỉ trên dữ liệu bình thường** (class 0). Mô hình học "thế nào là bình thường", sau đó bất kỳ giao dịch nào "khác biệt" sẽ bị đánh dấu là bất thường (gian lận).

```python
# Trích từ model_training.py
# Chỉ lấy giao dịch bình thường để train
X_train_normal = X_train[y_train == 0]  # 344 mẫu normal

iforest = IsolationForest(
    n_estimators=100,     # Số cây trong rừng
    contamination=0.05,   # Tỷ lệ bất thường dự kiến (5%)
    random_state=54,      # Seed cho reproducibility
    max_samples=128,      # Số mẫu mỗi cây lấy
    n_jobs=-1             # Dùng tất cả CPU
)
iforest.fit(X_train_normal)  # Train CHỈ trên normal

# Dự đoán: -1 = bất thường (fraud), 1 = bình thường
y_pred_raw = iforest.predict(X_test)
y_pred = np.where(y_pred_raw == -1, 1, 0)  # Chuyển về 0/1
```

**Giải thích các tham số:**

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `n_estimators` | 100 | Số cây cô lập (isolation trees) |
| `contamination` | 0.05 | Tỷ lệ dữ liệu được coi là bất thường (5%) |
| `max_samples` | 128 | Mỗi cây lấy 128 mẫu ngẫu nhiên để xây dựng |
| `random_state` | 54 | Seed cố định để kết quả tái lập được |

#### Bước 5: Đánh giá mô hình

**Các metrics được sử dụng:**

| Metric | Công thức | Ý nghĩa |
|---|---|---|
| **Accuracy** | (TP+TN) / Tổng | Tỷ lệ dự đoán đúng tổng thể |
| **Precision** | TP / (TP+FP) | Khi báo Fraud, đúng bao nhiêu % |
| **Recall** | TP / (TP+FN) | Trong tất cả Fraud thật, phát hiện được bao nhiêu % |
| **F1-Score** | 2 × (Prec × Rec) / (Prec + Rec) | Trung bình điều hòa của Precision và Recall |
| **ROC-AUC** | Diện tích dưới đường ROC | Khả năng phân biệt 2 class (1.0 = hoàn hảo) |

Trong đó:
- **TP** (True Positive): Fraud thật, dự đoán đúng là Fraud
- **TN** (True Negative): Valid thật, dự đoán đúng là Valid
- **FP** (False Positive): Valid thật, nhưng bị đoán nhầm là Fraud
- **FN** (False Negative): Fraud thật, nhưng bị đoán nhầm là Valid (nguy hiểm nhất!)

---

## 4. Cấu Trúc Code

### 4.1. Tổng quan file

```
main/
├── run_experiment.py        # File chính — chạy toàn bộ thực nghiệm
├── data_preprocessing.py    # Xử lý dữ liệu (load, EDA, outlier, sampling, split)
├── model_training.py        # Huấn luyện và đánh giá 3 mô hình
├── visualization.py         # Vẽ 8 biểu đồ theo bài báo
├── utils.py                 # Các hàm tiện ích dùng chung
├── tune_iforest.py          # Script tinh chỉnh tham số (không cần chạy lại)
└── output/                  # Kết quả (tự sinh khi chạy)
```

### 4.2. Luồng thực thi

Khi chạy `python run_experiment.py`, code thực hiện theo thứ tự:

```
run_experiment.py
    │
    ├── data_preprocessing.run_preprocessing_pipeline()
    │   ├── load_data()                    → Đọc creditcard.csv
    │   ├── exploratory_data_analysis()    → Thống kê cơ bản
    │   ├── handle_outliers()              → Xử lý outlier (cho supervised models)
    │   ├── random_under_sampling()        → Cân bằng dữ liệu
    │   └── split_dataset()               → Chia 70/30
    │
    ├── model_training.train_all_models()
    │   ├── train_isolation_forest()       → Train iForest (trên normal class)
    │   ├── train_adaboost()              → Train AdaBoost (so sánh)
    │   └── train_rf_adaboost()           → Train RF+AB (so sánh)
    │
    ├── So sánh kết quả với bài báo (Table III, IV)
    │
    └── visualization.generate_all_visualizations()
        ├── fig2: Class distribution
        ├── fig3: Correlation matrix
        ├── fig5: iForest performance
        ├── fig6: ROC curve
        └── fig7-10: Accuracy/Precision/Recall/F1 comparison
```

### 4.3. Chi tiết từng module

#### `data_preprocessing.py` — Xử lý dữ liệu

| Hàm | Chức năng |
|---|---|
| `load_data()` | Đọc file CSV, in thông tin cơ bản |
| `exploratory_data_analysis()` | Phân tích phân phối class, thống kê Amount |
| `handle_outliers()` | Xử lý giá trị cực đoan bằng IQR |
| `random_under_sampling()` | Cân bằng 2 class (492 mỗi class) |
| `split_dataset()` | Chia train/test 70/30 |
| `run_preprocessing_pipeline()` | Gọi tất cả hàm trên theo đúng thứ tự |

#### `model_training.py` — Huấn luyện mô hình

| Hàm | Chức năng |
|---|---|
| `train_isolation_forest()` | Train iForest trên class bình thường, dự đoán anomaly |
| `train_adaboost()` | Train AdaBoost (supervised, dùng cả 2 class) |
| `train_rf_adaboost()` | Train Random Forest + AdaBoost ensemble |
| `calculate_metrics()` | Tính Accuracy, Precision, Recall, F1, ROC-AUC |
| `train_all_models()` | Gọi cả 3 hàm train ở trên |

#### `visualization.py` — Trực quan hóa

| Hàm | Output |
|---|---|
| `plot_class_distribution()` | Fig 2: Biểu đồ phân phối class |
| `plot_correlation_matrix()` | Fig 3: Ma trận tương quan feature |
| `plot_iforest_performance()` | Fig 5: Biểu đồ per-class của iForest |
| `plot_roc_curve()` | Fig 6: Đường cong ROC |
| `plot_comparative_metric()` | Fig 7-10: So sánh Acc/Prec/Rec/F1 |

---

## 5. Kết Quả Đạt Được

### 5.1. iForest — Mô hình chính

| Metric | Fraud | Non-Fraud |
|---|---|---|
| **Precision** | 99.28% | 93.63% |
| **Recall** | 93.24% | 99.32% |
| **F1-Score** | 96.17% | 96.39% |

- **Accuracy**: 96.28%
- **ROC-AUC**: 0.9908

**Ý nghĩa thực tế:**
- Khi mô hình báo "Fraud", đúng **99.28%** trường hợp (Fraud Precision)
- Trong tất cả Fraud thật, mô hình phát hiện được **93.24%** (Fraud Recall)
- Chỉ bỏ sót 10 giao dịch fraud trên 148 giao dịch test

### 5.2. So sánh 3 mô hình

| Model | Accuracy | ROC-AUC | Đặc điểm |
|---|---|---|---|
| **iForest** | **96.28%** | **0.9908** | Anomaly detection, semi-supervised |
| RF+AB | 95.95% | 0.9836 | Ensemble supervised |
| AdaBoost | 92.57% | 0.9771 | Boosting supervised |

### 5.3. So sánh với bài báo

| Metric | Kết quả của chúng ta | Bài báo | Đánh giá |
|---|---|---|---|
| Accuracy | 96.28% | 98.65% | Gần (~2.4% gap) |
| Fraud Precision | **99.28%** | 96.32% | Vượt bài báo |
| ROC-AUC | **0.9908** | 0.98 | Vượt bài báo |

---

## 6. Điểm Quan Trọng Về Bài Báo

### 6.1. Table IV là so sánh liên bài (cross-study)

Bảng IV trong bài báo **KHÔNG phải** kết quả của cùng thực nghiệm:
- **AdaBoost (75%)**: Trích từ bài của Aruleba & Sun, 2024 [34]
- **RF+AB (94.14%)**: Trích từ bài của Feng & Kim, 2024 [35]
- **iForest (98.65%)**: Kết quả duy nhất của bài báo này

→ Chỉ có **iForest** là mô hình mà bài báo thực sự train và đánh giá.

### 6.2. Tại sao kết quả khác bài báo ~2%?

Dataset sau under-sampling rất nhỏ (984 mẫu, 344 mẫu training). Với dataset nhỏ:
- Thay đổi random seed có thể dao động 3-5% accuracy
- Bài báo không công bố chi tiết hyperparameter tuning
- Phương pháp (methodology) đã đúng, sai số nhỏ là bình thường

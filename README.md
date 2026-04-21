# Phát Hiện Gian Lận Thẻ Tín Dụng bằng Isolation Forest

Tái tạo thực nghiệm từ bài báo: **"Enhancing Financial Security Based on Machine Learning Techniques for Anomaly Detection in Fraud Transactions"** (Mani Gopalsamy, 2025)

---

## Giới Thiệu

Project này thực hiện lại thí nghiệm trong bài báo khoa học, sử dụng thuật toán **Isolation Forest (iForest)** để phát hiện giao dịch gian lận thẻ tín dụng. Pipeline xử lý bao gồm: tiền xử lý dữ liệu với xử lý outlier, cân bằng dữ liệu bằng Random Under-Sampling, và đánh giá mô hình bằng các chỉ số phân loại chuẩn.

## Dataset

- **Tên**: Credit Card Fraud (CCF) Dataset
- **Nguồn**: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Kích thước**: 284,807 giao dịch
  - 284,315 giao dịch hợp lệ (99.83%)
  - 492 giao dịch gian lận (0.17%)
- **Đặc trưng (Features)**: 31 thuộc tính
  - `V1` → `V28`: 28 đặc trưng đã biến đổi PCA (ẩn danh)
  - `Time`: Thời gian kể từ giao dịch đầu tiên
  - `Amount`: Số tiền giao dịch
  - `Class`: Nhãn phân loại (0 = Hợp lệ, 1 = Gian lận)

## Phương Pháp Thực Hiện

```
Dataset gốc (284,807 giao dịch)
    ↓
Tiền xử lý: Xử lý outlier (IQR) + Cân bằng dữ liệu (Under-Sampling → 492 mỗi lớp)
    ↓
Chia dữ liệu: 70% huấn luyện / 30% kiểm tra
    ↓
Huấn luyện mô hình: Isolation Forest (mô hình chính) + AdaBoost & RF+AB (so sánh)
    ↓
Đánh giá: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix
    ↓
Trực quan hóa: 8 biểu đồ theo bài báo
```

### Các bước chính

1. **Tiền xử lý dữ liệu**: Xử lý giá trị cực đoan bằng phương pháp IQR + Random Under-Sampling để cân bằng 2 lớp (984 mẫu)
2. **Chọn đặc trưng**: Sử dụng toàn bộ 31 features (V1-V28, Time, Amount)
3. **Huấn luyện mô hình**: Isolation Forest được huấn luyện chỉ trên lớp giao dịch bình thường (semi-supervised anomaly detection)
4. **Đánh giá**: Tính Accuracy, Precision, Recall, F1-Score, ROC-AUC và Confusion Matrix
5. **So sánh**: iForest vs AdaBoost vs Random Forest + AdaBoost

## Kết Quả

### Hiệu suất iForest theo từng lớp

| Chỉ số | Gian lận (Fraud) | Hợp lệ (Non-Fraud) |
|---|---|---|
| **Precision** | 99.28% | 93.63% |
| **Recall** | 93.24% | 99.32% |
| **F1-Score** | 96.17% | 96.39% |

### So sánh 3 mô hình

| Mô hình | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **iForest** | **96.28%** | **96.46%** | **96.28%** | **96.28%** | **0.9908** |
| RF+AdaBoost | 95.95% | 96.16% | 95.95% | 95.94% | 0.9836 |
| AdaBoost | 92.57% | 92.60% | 92.57% | 92.57% | 0.9771 |

### Đối chiếu với bài báo

| Chỉ số | Kết quả đạt được | Bài báo | Đánh giá |
|---|---|---|---|
| **Accuracy** | 96.28% | 98.65% | Gần (~2.4% chênh lệch) |
| **Fraud Precision** | 99.28% | 96.32% | Vượt bài báo |
| **ROC-AUC** | 0.9908 | 0.98 | Vượt bài báo |

> **Lưu ý về Table IV trong bài báo:** Kết quả AdaBoost (75%) và RF+AB (94.14%) trong bảng IV là kết quả **trích dẫn từ các bài báo khác** ([34] và [35]), không phải từ thực nghiệm trong bài báo này. Chỉ có iForest (98.65%) là kết quả do tác giả thực hiện.

## Các Biểu Đồ Được Tạo

| Biểu đồ | Mô tả |
|---|---|
| `fig2_class_distribution.png` | Phân phối lớp trước và sau cân bằng dữ liệu |
| `fig3_correlation_matrix.png` | Ma trận tương quan giữa các đặc trưng |
| `fig5_iforest_performance.png` | Biểu đồ hiệu suất iForest theo từng lớp |
| `fig6_roc_curve.png` | Đường cong ROC cho tất cả mô hình |
| `fig7_accuracy_comparison.png` | So sánh Accuracy giữa các mô hình |
| `fig8_precision_comparison.png` | So sánh Precision giữa các mô hình |
| `fig9_recall_comparison.png` | So sánh Recall giữa các mô hình |
| `fig10_f1_score_comparison.png` | So sánh F1-Score giữa các mô hình |

## Cấu Trúc Thư Mục

```
Anomaly_Detection/
├── dataset/
│   └── creditcard.csv              # Dataset CCF
├── main/
│   ├── run_experiment.py           # File chính — chạy toàn bộ thực nghiệm
│   ├── data_preprocessing.py       # Tải dữ liệu, EDA, xử lý outlier, under-sampling, chia tập
│   ├── model_training.py           # Huấn luyện và đánh giá 3 mô hình
│   ├── visualization.py            # Tạo 8 biểu đồ theo bài báo
│   ├── utils.py                    # Các hàm tiện ích dùng chung
│   ├── tune_iforest.py             # Script tinh chỉnh siêu tham số (không cần chạy lại)
│   └── output/                     # Thư mục chứa kết quả (tự động sinh khi chạy)
├── docs/
│   ├── HUONG_DAN_CHI_TIET.md       # Hướng dẫn chi tiết cho người mới
│   └── Bài báo gốc (.pdf / .txt)
└── README.md                       # File này
```

## Hướng Dẫn Chạy

### Cài đặt thư viện

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn tabulate
```

### Chạy thực nghiệm

```bash
cd main
python run_experiment.py
```

Tất cả kết quả sẽ được lưu vào thư mục `main/output/`:
- `experiment_log.txt` — Log đầy đủ với tất cả chỉ số đánh giá
- `results_comparison.csv` — Bảng so sánh kết quả dạng CSV
- `fig*.png` — 8 biểu đồ từ bài báo

> Mỗi lần chạy sẽ **ghi đè** kết quả cũ. Vì sử dụng `random_state` cố định nên kết quả luôn nhất quán.

## Công Nghệ Sử Dụng

- **Python 3.10+**
- **scikit-learn** — Isolation Forest, AdaBoost, Random Forest, các chỉ số đánh giá
- **imbalanced-learn** — Random Under-Sampling
- **pandas / numpy** — Xử lý dữ liệu
- **matplotlib / seaborn** — Trực quan hóa

## Tài Liệu Tham Khảo

> Mani Gopalsamy, "Enhancing Financial Security Based on Machine Learning Techniques for Anomaly Detection in Fraud Transactions," *International Journal of Current Engineering and Technology*, Vol.15, No.2, March/April 2025.

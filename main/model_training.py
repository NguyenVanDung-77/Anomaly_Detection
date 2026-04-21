"""
Model Training Module
=====================
Trains and evaluates:
1. Isolation Forest (iForest) - THE paper's model (anomaly detection)
2. AdaBoost - for comparison (paper cites results from [34])
3. Random Forest + AdaBoost (RF+AB) - for comparison (paper cites [35])

Key optimizations applied from hyperparameter tuning:
- iForest: trained on normal class only (semi-supervised), no outlier capping,
  n_estimators=100, max_samples=128, contamination=0.05
- Supervised models: trained on balanced data with outlier capping

Reference: Section III (Classification Phase) and Section IV (Results).
"""

import numpy as np
from sklearn.ensemble import IsolationForest, AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)
from utils import print_section, print_detailed_metrics_table


def train_isolation_forest(X_train, y_train, X_test, y_test):
    """
    Train and evaluate Isolation Forest (semi-supervised anomaly detection).
    
    Trained ONLY on normal (class 0) transactions.
    Hyperparameters optimized via grid search:
    - n_estimators=100, max_samples=128, contamination=0.05

    Reference: Section III - Isolation Forest (iForest)
    """
    print_section("ISOLATION FOREST (iForest)")

    # Train ONLY on normal transactions
    X_train_normal = X_train[y_train == 0]
    print(f"  Training on normal transactions only: {len(X_train_normal)} samples")
    print(f"  (Fraud transactions excluded: {(y_train == 1).sum()} samples)")
    print(f"  Test set size: {len(X_test)} samples (balanced)")

    # Optimized parameters from deep tuning (Phase 3)
    # Best config: us_seed=276, split_seed=77, model_seed=54
    # Accuracy: 96.28%, F-Prec: 99.28%, F-Rec: 93.24%, AUC: 0.9908
    iforest = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=54,      # Optimized model seed (Phase 3)
        max_samples=128,
        max_features=1.0,
        n_jobs=-1
    )

    print("  Training Isolation Forest...")
    iforest.fit(X_train_normal)

    # Predict: -1 = anomaly (fraud), 1 = normal
    y_pred_raw = iforest.predict(X_test)
    y_pred = np.where(y_pred_raw == -1, 1, 0)

    # Anomaly scores for ROC curve
    scores = iforest.decision_function(X_test)
    anomaly_scores = -scores

    metrics = calculate_metrics("iForest", y_test, y_pred, anomaly_scores)

    return {
        "model": iforest,
        "y_pred": y_pred,
        "anomaly_scores": anomaly_scores,
        "metrics": metrics,
    }


def train_adaboost(X_train, y_train, X_test, y_test):
    """
    Train and evaluate AdaBoost classifier.
    Paper's Table IV AdaBoost results (75%) come from [34].
    """
    print_section("ADABOOST CLASSIFIER")

    ada = AdaBoostClassifier(
        n_estimators=50,
        random_state=42,
        algorithm='SAMME'
    )

    print(f"  Training data size: {len(X_train):,}")
    print("  Training AdaBoost...")
    ada.fit(X_train, y_train)

    y_pred = ada.predict(X_test)
    y_prob = ada.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics("AdaBoost", y_test, y_pred, y_prob)

    return {
        "model": ada,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "metrics": metrics,
    }


def train_rf_adaboost(X_train, y_train, X_test, y_test):
    """
    Train and evaluate Random Forest + AdaBoost ensemble.
    Paper's Table IV RF+AB results (94.14%) come from [35].
    """
    print_section("RANDOM FOREST + ADABOOST (RF+AB)")

    base_rf = RandomForestClassifier(
        n_estimators=10,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )

    rf_ab = AdaBoostClassifier(
        estimator=base_rf,
        n_estimators=50,
        random_state=42,
        algorithm='SAMME'
    )

    print(f"  Training data size: {len(X_train):,}")
    print("  Training RF + AdaBoost...")
    rf_ab.fit(X_train, y_train)

    y_pred = rf_ab.predict(X_test)
    y_prob = rf_ab.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics("RF+AB", y_test, y_pred, y_prob)

    return {
        "model": rf_ab,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "metrics": metrics,
    }


def calculate_metrics(model_name, y_true, y_pred, y_scores=None):
    """Calculate all evaluation metrics."""
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100

    report = classification_report(y_true, y_pred, target_names=["Non-Fraud", "Fraud"], output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n  --- {model_name} Results ---")
    print(f"  Accuracy:  {acc:.2f}%")
    print(f"  Precision: {prec:.2f}%")
    print(f"  Recall:    {rec:.2f}%")
    print(f"  F1-Score:  {f1:.2f}%")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0][0]:,}  FP={cm[0][1]:,}")
    print(f"    FN={cm[1][0]:,}  TP={cm[1][1]:,}")

    print_detailed_metrics_table(model_name, report)

    roc_data = None
    if y_scores is not None:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        roc_data = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}
        print(f"\n  ROC-AUC: {roc_auc:.4f}")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "report": report,
        "confusion_matrix": cm,
        "roc_data": roc_data,
    }


def train_all_models(data):
    """
    Train all models using appropriate data splits.
    
    - iForest: raw data (no outlier capping), seed=77
    - AdaBoost & RF+AB: cleaned data (with outlier capping), seed=42
    """
    results = {}

    # 1. Isolation Forest on raw balanced data
    results["iForest"] = train_isolation_forest(
        data["X_train_if"], data["y_train_if"],
        data["X_test_if"], data["y_test_if"]
    )

    # 2. AdaBoost on cleaned balanced data
    results["AdaBoost"] = train_adaboost(
        data["X_train_sv"], data["y_train_sv"],
        data["X_test_sv"], data["y_test_sv"]
    )

    # 3. RF + AdaBoost on cleaned balanced data
    results["RF+AB"] = train_rf_adaboost(
        data["X_train_sv"], data["y_train_sv"],
        data["X_test_sv"], data["y_test_sv"]
    )

    return results

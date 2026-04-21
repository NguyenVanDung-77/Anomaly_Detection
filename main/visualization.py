"""
Visualization Module
====================
Generates all figures from the paper:
- Figure 2: Class Distribution Before & After Resampling
- Figure 3: Correlation Matrix Heatmap
- Figure 5: iForest Performance Metrics Bar Chart
- Figure 6: ROC Curve
- Figures 7-10: Comparative charts (Accuracy, Precision, Recall, F1-Score)

All figures are saved to main/output/
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
from utils import OUTPUT_DIR, ensure_output_dir


# Style configuration
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    "iForest": "#2196F3",
    "RF+AB": "#FF9800",
    "AdaBoost": "#F44336",
}
FRAUD_COLORS = ["#4CAF50", "#F44336"]  # Valid=green, Fraud=red


def plot_class_distribution(before_counts, after_counts):
    """
    Figure 2: Class Distribution Before and After Resampling.
    
    Shows side-by-side bar charts comparing class imbalance
    before and after random under-sampling.
    """
    ensure_output_dir()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Before resampling
    labels = ["Valid (0)", "Fraud (1)"]
    axes[0].bar(labels, [before_counts[0], before_counts[1]], color=FRAUD_COLORS, edgecolor="black")
    axes[0].set_title("Before Resampling", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Number of Transactions", fontsize=12)
    for i, v in enumerate([before_counts[0], before_counts[1]]):
        axes[0].text(i, v + v * 0.01, f"{v:,}", ha="center", fontsize=10, fontweight="bold")

    # After resampling
    axes[1].bar(labels, [after_counts[0], after_counts[1]], color=FRAUD_COLORS, edgecolor="black")
    axes[1].set_title("After Resampling (Under-Sampling)", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("Number of Transactions", fontsize=12)
    for i, v in enumerate([after_counts[0], after_counts[1]]):
        axes[1].text(i, v + v * 0.02, f"{v:,}", ha="center", fontsize=10, fontweight="bold")

    fig.suptitle("Figure 2: Class Distribution Before and After Resampling for Fraud Detection",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "fig2_class_distribution.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def plot_correlation_matrix(df):
    """
    Figure 3: Correlation Matrix of Important Features.
    
    Shows heatmap of feature correlations (V1-V28, Time, Amount).
    """
    ensure_output_dir()

    features = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    corr = df[features].corr()

    fig, ax = plt.subplots(figsize=(16, 12))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0,
                xticklabels=features, yticklabels=features,
                linewidths=0.5, ax=ax)
    ax.set_title("Figure 3: Correlation Matrix of Important Features",
                 fontsize=14, fontweight="bold", pad=20)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "fig3_correlation_matrix.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def plot_iforest_performance(metrics):
    """
    Figure 5: ML-Based Fraud Detection Performance Evaluation.
    
    Bar chart showing iForest's Accuracy, Precision, Recall, F1-Score
    for both Fraud and Non-Fraud classes.
    """
    ensure_output_dir()

    report = metrics["report"]
    fraud = report.get("Fraud", {})
    non_fraud = report.get("Non-Fraud", {})

    categories = ["Accuracy", "Precision", "Recall", "F1-Score"]
    fraud_values = [
        metrics["accuracy"],
        fraud.get("precision", 0) * 100,
        fraud.get("recall", 0) * 100,
        fraud.get("f1-score", 0) * 100,
    ]
    non_fraud_values = [
        metrics["accuracy"],
        non_fraud.get("precision", 0) * 100,
        non_fraud.get("recall", 0) * 100,
        non_fraud.get("f1-score", 0) * 100,
    ]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, fraud_values, width, label="Fraud", color="#F44336", edgecolor="black")
    bars2 = ax.bar(x + width / 2, non_fraud_values, width, label="Non-Fraud", color="#4CAF50", edgecolor="black")

    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_title("Figure 5: Performance Metric on Credit Card Data for Fraud Transactions (iForest)",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(90, 100)
    ax.grid(axis="y", alpha=0.3)

    # Add value labels
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                f"{height:.2f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "fig5_iforest_performance.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def plot_roc_curve(all_results, y_test=None, anomaly_scores=None):
    """
    Figure 6: ROC Curve for Fraud Detection Using Machine Learning.
    
    Matches paper format: per-class ROC (class -1, class 1),
    micro-average, and macro-average — for iForest only.
    """
    ensure_output_dir()

    fig, ax = plt.subplots(figsize=(8, 7))

    if y_test is not None and anomaly_scores is not None:
        # Binarize labels for multi-class ROC (class 0 = non-fraud, class 1 = fraud)
        n_classes = 2
        y_bin = label_binarize(y_test, classes=[0, 1])
        # For binary case, label_binarize returns shape (n, 1), need (n, 2)
        y_bin = np.hstack([1 - y_bin, y_bin])

        # Scores: anomaly_scores is high for fraud
        # class -1 (non-fraud): score = -anomaly_scores (high for non-fraud)
        # class 1 (fraud): score = anomaly_scores (high for fraud)
        scores_per_class = np.column_stack([-anomaly_scores, anomaly_scores])

        fpr = dict()
        tpr = dict()
        roc_auc = dict()

        # Per-class ROC
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], scores_per_class[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        # Micro-average ROC
        fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), scores_per_class.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

        # Macro-average ROC
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
        mean_tpr /= n_classes
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

        # Plot per-class curves
        ax.plot(fpr[0], tpr[0], color="#2E7D32", linewidth=2,
                label=f"ROC curve of class -1 (area = {roc_auc[0]:.2f})")
        ax.plot(fpr[1], tpr[1], color="#1565C0", linewidth=2,
                label=f"ROC curve of class 1 (area = {roc_auc[1]:.2f})")

        # Plot micro-average
        ax.plot(fpr["micro"], tpr["micro"], color="#D32F2F", linewidth=2,
                linestyle=":",
                label=f"micro-average ROC curve (area = {roc_auc['micro']:.2f})")

        # Plot macro-average
        ax.plot(fpr["macro"], tpr["macro"], color="#7B1FA2", linewidth=2,
                linestyle=":",
                label=f"macro-average ROC curve (area = {roc_auc['macro']:.2f})")
    else:
        # Fallback: plot per-model ROC
        for model_name, results in all_results.items():
            roc_data = results["metrics"].get("roc_data")
            if roc_data:
                color = COLORS.get(model_name, "#333333")
                ax.plot(roc_data["fpr"], roc_data["tpr"],
                        label=f"{model_name} (AUC = {roc_data['auc']:.2f})",
                        color=color, linewidth=2)

    # Diagonal line (random classifier)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC = 0.50)")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Figure 6: ROC Curve for Fraud Detection Using Machine Learning",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "fig6_roc_curve.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def plot_comparative_metric(all_results, metric_key, metric_label, figure_num):
    """
    Figures 7-10: Comparative bar charts for each metric across models.
    
    Args:
        all_results: dict of model results
        metric_key: key in metrics dict ('accuracy', 'precision', 'recall', 'f1_score')
        metric_label: Display label for the metric
        figure_num: Figure number (7, 8, 9, or 10)
    """
    ensure_output_dir()

    models = list(all_results.keys())
    values = [all_results[m]["metrics"][metric_key] for m in models]
    colors = [COLORS.get(m, "#333333") for m in models]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(models, values, color=colors, edgecolor="black", width=0.5)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.3,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_ylabel(f"{metric_label} (%)", fontsize=12)
    ax.set_title(f"Figure {figure_num}: {metric_label} Comparison of ML Models for Anomaly Detection",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Set y-axis range
    min_val = min(values)
    ax.set_ylim(max(0, min_val - 15), 105)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, f"fig{figure_num}_{metric_key}_comparison.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def generate_all_visualizations(data, all_results):
    """
    Generate all figures from the paper.
    
    Args:
        data: Preprocessed data dict from data_preprocessing
        all_results: Dict of all model results from model_training
    """
    print("\n" + "=" * 60)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 60)

    # Figure 2: Class Distribution
    plot_class_distribution(data["before_counts"], data["after_counts"])

    # Figure 3: Correlation Matrix
    plot_correlation_matrix(data["df_original"])

    # Figure 5: iForest Performance (per-class)
    plot_iforest_performance(all_results["iForest"]["metrics"])

    # Figure 6: ROC Curve (per-class, matching paper format)
    y_test_if = data.get("y_test_if")
    anomaly_scores = all_results["iForest"].get("anomaly_scores")
    plot_roc_curve(all_results, y_test=y_test_if, anomaly_scores=anomaly_scores)

    # Figure 7: Accuracy Comparison
    plot_comparative_metric(all_results, "accuracy", "Accuracy", 7)

    # Figure 8: Precision Comparison
    plot_comparative_metric(all_results, "precision", "Precision", 8)

    # Figure 9: Recall Comparison
    plot_comparative_metric(all_results, "recall", "Recall", 9)

    # Figure 10: F1-Score Comparison
    plot_comparative_metric(all_results, "f1_score", "F1-Score", 10)

    print(f"\n  All figures saved to: {OUTPUT_DIR}")

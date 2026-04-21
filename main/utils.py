"""
Utility functions for the Credit Card Fraud Detection experiment.
"""

import os
import numpy as np
import pandas as pd
from tabulate import tabulate


# Output directory for all generated figures and results
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_metrics_table(results: dict):
    """
    Print a nicely formatted metrics comparison table.
    
    Args:
        results: dict of {model_name: {metric_name: value}}
    """
    headers = ["Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)"]
    rows = []
    for model_name, metrics in results.items():
        rows.append([
            model_name,
            f"{metrics['accuracy']:.2f}",
            f"{metrics['precision']:.2f}",
            f"{metrics['recall']:.2f}",
            f"{metrics['f1_score']:.2f}",
        ])
    print(tabulate(rows, headers=headers, tablefmt="grid"))


def print_detailed_metrics_table(model_name, report_dict):
    """
    Print per-class metrics (Fraud / Non-Fraud) like Table III in the paper.
    
    Args:
        model_name: Name of the model
        report_dict: classification_report output as dict
    """
    headers = ["Classifier", "Accuracy", "Precision", "Recall", "F1 Score"]
    sub_headers = ["", "Fraud", "Non-Fraud", "Fraud", "Non-Fraud", "Fraud", "Non-Fraud", "Fraud", "Non-Fraud"]

    fraud = report_dict.get("Fraud", report_dict.get("1", report_dict.get("1.0", {})))
    non_fraud = report_dict.get("Non-Fraud", report_dict.get("0", report_dict.get("0.0", {})))
    acc = report_dict.get("accuracy", 0)

    print(f"\n  Table: Performance Metrics of {model_name} for Fraud and Non-Fraud Detection")
    print("-" * 90)
    print(f"  {'':12s} | {'Accuracy':^18s} | {'Precision':^18s} | {'Recall':^18s} | {'F1 Score':^18s}")
    print(f"  {'':12s} | {'Fraud':>8s} {'Non-F':>8s} | {'Fraud':>8s} {'Non-F':>8s} | {'Fraud':>8s} {'Non-F':>8s} | {'Fraud':>8s} {'Non-F':>8s}")
    print("-" * 90)
    print(f"  {model_name:12s} | {acc*100:7.2f}% {acc*100:7.2f}% | "
          f"{fraud.get('precision',0)*100:7.2f}% {non_fraud.get('precision',0)*100:7.2f}% | "
          f"{fraud.get('recall',0)*100:7.2f}% {non_fraud.get('recall',0)*100:7.2f}% | "
          f"{fraud.get('f1-score',0)*100:7.2f}% {non_fraud.get('f1-score',0)*100:7.2f}%")
    print("-" * 90)


def save_results_to_csv(results: dict, filename="results_comparison.csv"):
    """Save comparative results to CSV."""
    ensure_output_dir()
    rows = []
    for model_name, metrics in results.items():
        rows.append({
            "Model": model_name,
            "Accuracy (%)": round(metrics["accuracy"], 2),
            "Precision (%)": round(metrics["precision"], 2),
            "Recall (%)": round(metrics["recall"], 2),
            "F1-Score (%)": round(metrics["f1_score"], 2),
        })
    df = pd.DataFrame(rows)
    filepath = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"\n  Results saved to: {filepath}")

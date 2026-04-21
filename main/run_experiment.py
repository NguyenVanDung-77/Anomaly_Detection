"""
Run Experiment - Main Entry Point
==================================
Reproduces the experiment from the paper:
"Enhancing Financial Security Based on Machine Learning Techniques
 for Anomaly Detection in Fraud Transactions"

Usage:
    cd main
    python run_experiment.py
"""

import sys
import os
import time
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import run_preprocessing_pipeline
from model_training import train_all_models
from visualization import generate_all_visualizations
from utils import print_section, print_metrics_table, save_results_to_csv


def main():
    """Run the complete experiment pipeline."""
    start_time = time.time()

    print("\n" + "#" * 60)
    print("#" + " " * 58 + "#")
    print("#   CREDIT CARD FRAUD DETECTION EXPERIMENT REPRODUCTION    #")
    print("#   Using Isolation Forest for Anomaly Detection           #")
    print("#" + " " * 58 + "#")
    print("#" * 60)

    # =========================================================
    # PHASE 1: Data Preprocessing
    # =========================================================
    data = run_preprocessing_pipeline()

    # =========================================================
    # PHASE 2: Model Training & Evaluation
    # =========================================================
    print_section("PHASE 2: MODEL TRAINING & EVALUATION")
    all_results = train_all_models(data)

    # =========================================================
    # PHASE 3: Comparative Analysis
    # =========================================================
    print_section("COMPARATIVE ANALYSIS")

    # Our results
    print("\n  === Our Experiment Results ===")
    comparison = {}
    for model_name, results in all_results.items():
        comparison[model_name] = {
            "accuracy": results["metrics"]["accuracy"],
            "precision": results["metrics"]["precision"],
            "recall": results["metrics"]["recall"],
            "f1_score": results["metrics"]["f1_score"],
        }
    print_metrics_table(comparison)

    # Paper's Table III
    print("\n  === Paper's Table III: iForest Per-Class Results ===")
    paper_table3 = {
        "iForest-Fraud (Paper)": {"accuracy": 96.34, "precision": 96.32, "recall": 97.31, "f1_score": 95.06},
        "iForest-NonFraud (Paper)": {"accuracy": 98.70, "precision": 98.09, "recall": 98.47, "f1_score": 98.21},
    }
    print_metrics_table(paper_table3)

    # Paper's Table IV
    print("\n  === Paper's Table IV: Comparison with Other Studies ===")
    print("  (AdaBoost from [34], RF+AB from [35] - different papers)")
    paper_table4 = {
        "iForest (Paper)": {"accuracy": 98.65, "precision": 98.20, "recall": 98.64, "f1_score": 98.52},
        "RF+AB [35]": {"accuracy": 94.14, "precision": 94.61, "recall": 93.72, "f1_score": 94.00},
        "AdaBoost [34]": {"accuracy": 75.00, "precision": 78.00, "recall": 40.00, "f1_score": 83.00},
    }
    print_metrics_table(paper_table4)

    # Save results
    save_results_to_csv(comparison)

    # =========================================================
    # PHASE 4: Generate Visualizations
    # =========================================================
    generate_all_visualizations(data, all_results)

    # =========================================================
    # SUMMARY
    # =========================================================
    elapsed = time.time() - start_time
    print_section("EXPERIMENT COMPLETE")
    print(f"  Total execution time: {elapsed:.1f} seconds")
    print(f"  Output directory: {os.path.join(os.path.dirname(__file__), 'output')}")
    print(f"\n  Generated files:")

    output_dir = os.path.join(os.path.dirname(__file__), "output")
    if os.path.exists(output_dir):
        for f in sorted(os.listdir(output_dir)):
            print(f"    - {f}")

    print("\n  Experiment reproduction completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

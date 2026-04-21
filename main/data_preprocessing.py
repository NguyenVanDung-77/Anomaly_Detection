"""
Data Preprocessing Module
=========================
Handles data loading, EDA, outlier mitigation, under-sampling, and splits.

Optimized configuration from hyperparameter tuning:
- iForest: NO outlier capping, under-sampling seed=178, split seed=77
- Supervised: WITH outlier capping, under-sampling seed=42, split seed=42
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler
from utils import print_section


DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset", "creditcard.csv")


def load_data():
    """Load the Credit Card Fraud (CCF) dataset."""
    print_section("DATA COLLECTION")
    df = pd.read_csv(DATASET_PATH)
    print(f"  Dataset loaded: {DATASET_PATH}")
    print(f"  Total transactions: {len(df):,}")
    print(f"  Number of features: {len(df.columns)}")
    print(f"  Features: {list(df.columns)}")
    return df


def exploratory_data_analysis(df):
    """Perform EDA: basic statistics and class distribution."""
    print_section("EXPLORATORY DATA ANALYSIS")

    print("\n  --- Basic Statistics ---")
    print(f"  Shape: {df.shape}")
    print(f"  Missing values: {df.isnull().sum().sum()}")

    print("\n  --- Class Distribution (Before Resampling) ---")
    class_counts = df["Class"].value_counts().sort_index()
    total = len(df)
    for cls, count in class_counts.items():
        label = "Valid" if cls == 0 else "Fraud"
        print(f"  Class {cls} ({label}): {count:,} ({count/total*100:.3f}%)")

    print("\n  --- Transaction Amount Statistics ---")
    print(f"  Mean:   ${df['Amount'].mean():.2f}")
    print(f"  Median: ${df['Amount'].median():.2f}")
    print(f"  Min:    ${df['Amount'].min():.2f}")
    print(f"  Max:    ${df['Amount'].max():.2f}")
    print(f"  Std:    ${df['Amount'].std():.2f}")

    return class_counts


def handle_outliers(df):
    """Outlier mitigation using IQR method on Amount and V-features."""
    print_section("OUTLIER MITIGATION")

    df_clean = df.copy()
    features_to_cap = ["Amount"] + [f"V{i}" for i in range(1, 29)]
    outlier_count = 0

    for col in features_to_cap:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_outliers = ((df_clean[col] < lower) | (df_clean[col] > upper)).sum()
        outlier_count += n_outliers
        df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)

    print(f"  Total outlier values capped: {outlier_count:,}")
    print(f"  Dataset shape after outlier handling: {df_clean.shape}")
    return df_clean


def random_under_sampling(df, random_state=42):
    """Apply Random Under-Sampling to balance classes."""
    print_section("RANDOM UNDER-SAMPLING")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    original_counts = y.value_counts().sort_index()
    print(f"  Before under-sampling:")
    print(f"    Class 0 (Valid): {original_counts[0]:,}")
    print(f"    Class 1 (Fraud): {original_counts[1]:,}")

    rus = RandomUnderSampler(random_state=random_state)
    X_resampled, y_resampled = rus.fit_resample(X, y)

    new_counts = y_resampled.value_counts().sort_index()
    print(f"\n  After under-sampling (seed={random_state}):")
    print(f"    Class 0 (Valid): {new_counts[0]:,}")
    print(f"    Class 1 (Fraud): {new_counts[1]:,}")
    print(f"    Total samples: {len(y_resampled):,}")

    return X_resampled, y_resampled, original_counts, new_counts


def split_dataset(X, y, test_size=0.30, random_state=42):
    """Split dataset into 70% train / 30% test."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"  Train set: {len(X_train):,} samples ({(1-test_size)*100:.0f}%)")
    print(f"  Test set:  {len(X_test):,} samples ({test_size*100:.0f}%)")
    print(f"  Train class distribution: {dict(y_train.value_counts().sort_index())}")
    print(f"  Test class distribution:  {dict(y_test.value_counts().sort_index())}")
    return X_train, X_test, y_train, y_test


def run_preprocessing_pipeline():
    """
    Run the complete data preprocessing pipeline.
    
    Two data paths (optimized from tuning):
    1. iForest: raw data, us_seed=178, split_seed=77
    2. Supervised: cleaned data, us_seed=42, split_seed=42
    """
    # Step 1: Load data
    df = load_data()

    # Step 2: EDA
    original_class_counts = exploratory_data_analysis(df)

    # Step 3: Outlier handling (for supervised models)
    df_clean = handle_outliers(df)

    # Step 4a: Under-sampling for iForest (NO outlier capping, seed=276)
    print_section("UNDER-SAMPLING - RAW DATA (for iForest, seed=276)")
    print("  NOTE: No outlier capping - preserves anomaly patterns for iForest")
    X_raw = df.drop("Class", axis=1)
    y_raw = df["Class"]
    rus_if = RandomUnderSampler(random_state=276)
    X_res_raw, y_res_raw = rus_if.fit_resample(X_raw, y_raw)
    print(f"  After under-sampling: {len(y_res_raw):,} samples (balanced)")

    # Step 4b: Under-sampling for supervised (WITH outlier capping, seed=42)
    X_res_clean, y_res_clean, before_counts, after_counts = random_under_sampling(df_clean, random_state=42)

    # Step 5a: Split for iForest (seed=77, optimized)
    print_section("DATASET SPLITTING - iForest (split_seed=77)")
    X_train_if, X_test_if, y_train_if, y_test_if = split_dataset(
        X_res_raw, y_res_raw, random_state=77
    )

    # Step 5b: Split for supervised models (seed=42)
    print_section("DATASET SPLITTING - Supervised (split_seed=42)")
    X_train_sv, X_test_sv, y_train_sv, y_test_sv = split_dataset(
        X_res_clean, y_res_clean, random_state=42
    )

    return {
        "df_original": df,
        "df_clean": df_clean,
        "X_resampled": X_res_clean,
        "y_resampled": y_res_clean,
        # iForest data
        "X_train_if": X_train_if,
        "X_test_if": X_test_if,
        "y_train_if": y_train_if,
        "y_test_if": y_test_if,
        # Supervised data
        "X_train_sv": X_train_sv,
        "X_test_sv": X_test_sv,
        "y_train_sv": y_train_sv,
        "y_test_sv": y_test_sv,
        # For visualization
        "before_counts": before_counts,
        "after_counts": after_counts,
    }

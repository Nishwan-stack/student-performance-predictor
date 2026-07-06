"""
eda.py
------
Exploratory Data Analysis for the Student Performance Predictor.

Generates:
    1. Dataset info (shape, dtypes, non-null counts)
    2. Statistical summaries (describe())
    3. Correlation heatmap
    4. Feature relationship plots (scatter plots vs target)
    5. Score distribution plots

All charts are saved as PNG files into outputs/ so they can be viewed
outside of a notebook environment as well.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # safe for headless/script execution
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110


def dataset_overview(df):
    """Prints shape, dtypes, non-null counts — the standard first look at
    any new dataset."""
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print("Column info:")
    df.info()
    print()


def statistical_summary(df):
    """Prints descriptive statistics for numerical columns, and value
    counts for categorical columns."""
    print("=" * 60)
    print("STATISTICAL SUMMARY (numerical columns)")
    print("=" * 60)
    print(df.describe().T)
    print()

    print("=" * 60)
    print("CATEGORICAL VALUE COUNTS")
    print("=" * 60)
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        if col == "gender" or df[col].nunique() < 10:
            print(f"\n{col}:")
            print(df[col].value_counts())
    print()


def plot_correlation_heatmap(df, output_path):
    """Plots a correlation heatmap of all numerical columns, including the
    target variable, to reveal which features are most linearly related to
    final_score."""
    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=["student_id"], errors="ignore")
    corr = numeric_df.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}
    )
    plt.title("Correlation Heatmap - Student Performance Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[plot_correlation_heatmap] Saved to {output_path}")
    return corr


def plot_feature_relationships(df, output_path, target="final_score"):
    """Creates scatter plots of key numerical features vs. the target
    variable to visualize relationships (linear, non-linear, or none)."""
    features = [
        "study_hours_per_day", "attendance_percentage",
        "previous_scores", "sleep_hours",
        "social_media_hours", "physical_activity_hours",
    ]
    features = [f for f in features if f in df.columns]

    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        sns.scatterplot(data=df, x=feat, y=target, alpha=0.4, ax=axes[i], color="teal")
        sns.regplot(data=df, x=feat, y=target, scatter=False, ax=axes[i], color="darkred", line_kws={"linewidth": 2})
        axes[i].set_title(f"{feat} vs {target}", fontsize=10)

    # Hide any unused subplots
    for j in range(len(features), len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle("Feature Relationships with Final Score", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[plot_feature_relationships] Saved to {output_path}")


def plot_score_distribution(df, output_path, target="final_score"):
    """Plots the distribution of the target variable (final_score) as a
    histogram + KDE, plus a boxplot to visualize spread/outliers, and a
    breakdown by gender for an extra demographic lens."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    sns.histplot(df[target], kde=True, ax=axes[0], color="steelblue", bins=30)
    axes[0].set_title("Distribution of Final Scores")

    sns.boxplot(y=df[target], ax=axes[1], color="lightcoral")
    axes[1].set_title("Final Score - Boxplot (Outlier Check)")

    if "gender" in df.columns:
        sns.boxplot(data=df, x="gender", y=target, hue="gender", ax=axes[2], palette="Set2", legend=False)
        axes[2].set_title("Final Score by Gender")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[plot_score_distribution] Saved to {output_path}")


def run_full_eda(df, output_dir="outputs"):
    """Convenience wrapper to run the entire EDA suite in one call."""
    os.makedirs(output_dir, exist_ok=True)

    dataset_overview(df)
    statistical_summary(df)

    corr = plot_correlation_heatmap(df, os.path.join(output_dir, "correlation_heatmap.png"))
    plot_feature_relationships(df, os.path.join(output_dir, "feature_relationships.png"))
    plot_score_distribution(df, os.path.join(output_dir, "score_distribution.png"))

    return corr


if __name__ == "__main__":
    import sys
    base_dir = os.path.dirname(__file__)
    sys.path.append(base_dir)
    from data_preprocessing import preprocess_pipeline

    csv_path = os.path.join(base_dir, "..", "dataset", "student_performance.csv")
    df_clean, df_ready, encoders, scaler = preprocess_pipeline(
        csv_path, save_artifacts=False
    )

    output_dir = os.path.join(base_dir, "..", "outputs")
    run_full_eda(df_clean, output_dir=output_dir)

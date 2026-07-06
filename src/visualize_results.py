"""
visualize_results.py
----------------------
Generates the final set of evaluation visualizations:

    1. Actual vs Predicted Score scatter plots (one per model + combined)
    2. Feature Importance bar chart
    3. Model comparison bar chart (R2, MAE side by side)

All plots are saved to outputs/.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

base_dir = os.path.dirname(__file__)
sys.path.append(base_dir)


def plot_actual_vs_predicted(predictions, output_path):
    """Plots Actual vs Predicted final scores for each trained model,
    side by side. A perfect model would have all points fall on the
    diagonal y = x line."""
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5.5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, predictions.items()):
        y_test, y_pred = data["y_test"], data["y_pred"]
        ax.scatter(y_test, y_pred, alpha=0.4, color="steelblue", edgecolor="none")

        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction")

        ax.set_xlabel("Actual Final Score")
        ax.set_ylabel("Predicted Final Score")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)

    plt.suptitle("Actual vs Predicted Scores - Model Comparison", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[plot_actual_vs_predicted] Saved to {output_path}")


def plot_feature_importance_chart(importance_df, output_path, top_n=10):
    """Horizontal bar chart of feature importances, most important on top."""
    top_features = importance_df.head(top_n).sort_values("importance")

    plt.figure(figsize=(9, 6))
    bars = plt.barh(top_features["feature"], top_features["importance"], color="mediumseagreen")
    plt.xlabel("Relative Importance")
    plt.title("Feature Importance (Random Forest)", fontsize=13, fontweight="bold")

    for bar, val in zip(bars, top_features["importance"]):
        plt.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[plot_feature_importance_chart] Saved to {output_path}")


def plot_model_comparison_bars(results_df, output_path):
    """Bar charts comparing R2 Score and MAE across all trained models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(data=results_df, x="Model", y="R2 Score", hue="Model", ax=axes[0], palette="viridis", legend=False)
    axes[0].set_title("R² Score by Model (higher is better)")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(data=results_df, x="Model", y="MAE", hue="Model", ax=axes[1], palette="rocket", legend=False)
    axes[1].set_title("Mean Absolute Error by Model (lower is better)")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[plot_model_comparison_bars] Saved to {output_path}")


if __name__ == "__main__":
    from data_preprocessing import preprocess_pipeline
    from train_models import prepare_model_data, train_and_evaluate_models, save_best_model
    from feature_engineering import explain_feature_importance

    csv_path = os.path.join(base_dir, "..", "dataset", "student_performance.csv")
    models_dir = os.path.join(base_dir, "..", "models")
    output_dir = os.path.join(base_dir, "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)

    df_clean, _, _, _ = preprocess_pipeline(csv_path, save_artifacts=True, artifacts_dir=models_dir)
    X, y, selected_features, importance_df, encoders, scaler = prepare_model_data(df_clean)

    results_df, fitted_models, predictions, split_data = train_and_evaluate_models(X, y)
    save_best_model(results_df, fitted_models, models_dir=models_dir)

    plot_actual_vs_predicted(predictions, os.path.join(output_dir, "actual_vs_predicted.png"))
    plot_feature_importance_chart(importance_df, os.path.join(output_dir, "feature_importance.png"))
    plot_model_comparison_bars(results_df, os.path.join(output_dir, "model_comparison.png"))

    print("\nAll visualizations generated successfully in outputs/")

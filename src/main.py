"""
main.py
--------
Single entry-point script that runs the ENTIRE Student Performance Predictor
pipeline end-to-end, in order:

    1. Generate dataset (if not already present)
    2. Load & clean data (missing values, duplicates)
    3. Exploratory Data Analysis (stats + charts)
    4. Feature engineering + feature selection
    5. Train Linear Regression, Decision Tree, Random Forest
    6. Evaluate with MAE / MSE / RMSE / R2 / Cross-Validation
    7. Generate all visualizations
    8. Save trained models + a text summary report

Run with:
    python src/main.py
"""

import os
import sys
import time

base_dir = os.path.dirname(__file__)
sys.path.append(base_dir)

from data_preprocessing import preprocess_pipeline
from eda import run_full_eda
from feature_engineering import explain_feature_importance
from train_models import prepare_model_data, train_and_evaluate_models, save_best_model
from visualize_results import (
    plot_actual_vs_predicted,
    plot_feature_importance_chart,
    plot_model_comparison_bars,
)

DATASET_PATH = os.path.join(base_dir, "..", "dataset", "student_performance.csv")
MODELS_DIR = os.path.join(base_dir, "..", "models")
OUTPUTS_DIR = os.path.join(base_dir, "..", "outputs")


def print_header(title):
    print("\n" + "#" * 70)
    print(f"# {title}")
    print("#" * 70)


def main():
    start_time = time.time()

    # ------------------------------------------------------------------
    # STEP 0: Ensure dataset exists
    # ------------------------------------------------------------------
    print_header("STEP 0: DATASET CHECK")
    if not os.path.exists(DATASET_PATH):
        print("Dataset not found — generating synthetic dataset...")
        from generate_dataset import generate_student_data, inject_data_quality_issues
        df = generate_student_data()
        df = inject_data_quality_issues(df)
        os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
        df.to_csv(DATASET_PATH, index=False)
        print(f"Dataset created at {DATASET_PATH}")
    else:
        print(f"Dataset found at {DATASET_PATH}")

    # ------------------------------------------------------------------
    # STEP 1: Data Processing
    # ------------------------------------------------------------------
    print_header("STEP 1: DATA LOADING & CLEANING")
    df_clean, _, encoders, scaler = preprocess_pipeline(
        DATASET_PATH, save_artifacts=True, artifacts_dir=MODELS_DIR
    )

    # ------------------------------------------------------------------
    # STEP 2: Exploratory Data Analysis
    # ------------------------------------------------------------------
    print_header("STEP 2: EXPLORATORY DATA ANALYSIS")
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    run_full_eda(df_clean, output_dir=OUTPUTS_DIR)

    # ------------------------------------------------------------------
    # STEP 3: Feature Engineering + Selection
    # ------------------------------------------------------------------
    print_header("STEP 3: FEATURE ENGINEERING & SELECTION")
    X, y, selected_features, importance_df, encoders, scaler = prepare_model_data(df_clean)
    explain_feature_importance(importance_df)

    # ------------------------------------------------------------------
    # STEP 4 & 5: Model Training + Evaluation
    # ------------------------------------------------------------------
    print_header("STEP 4: MODEL TRAINING & EVALUATION")
    results_df, fitted_models, predictions, split_data = train_and_evaluate_models(X, y)

    print("\nModel Comparison Summary:")
    print(results_df.to_string(index=False))

    best_name, best_model = save_best_model(results_df, fitted_models, models_dir=MODELS_DIR)

    import joblib
    joblib.dump(selected_features, os.path.join(MODELS_DIR, "selected_features.pkl"))
    joblib.dump(importance_df, os.path.join(MODELS_DIR, "feature_importance.pkl"))
    results_df.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)

    # ------------------------------------------------------------------
    # STEP 6: Visualizations
    # ------------------------------------------------------------------
    print_header("STEP 5: GENERATING VISUALIZATIONS")
    plot_actual_vs_predicted(predictions, os.path.join(OUTPUTS_DIR, "actual_vs_predicted.png"))
    plot_feature_importance_chart(importance_df, os.path.join(OUTPUTS_DIR, "feature_importance.png"))
    plot_model_comparison_bars(results_df, os.path.join(OUTPUTS_DIR, "model_comparison.png"))

    # ------------------------------------------------------------------
    # STEP 7: Final Summary Report
    # ------------------------------------------------------------------
    print_header("STEP 6: FINAL SUMMARY REPORT")
    elapsed = time.time() - start_time
    report_lines = [
        "STUDENT PERFORMANCE PREDICTOR - RUN SUMMARY",
        "=" * 50,
        f"Dataset: {DATASET_PATH}",
        f"Rows after cleaning: {len(df_clean)}",
        f"Selected features ({len(selected_features)}): {', '.join(selected_features)}",
        "",
        "Model Comparison:",
        results_df.to_string(index=False),
        "",
        f"Best Model: {best_name}",
        f"Total pipeline runtime: {elapsed:.2f} seconds",
    ]
    report_text = "\n".join(report_lines)
    print(report_text)

    with open(os.path.join(OUTPUTS_DIR, "summary_report.txt"), "w") as f:
        f.write(report_text)

    print(f"\nAll outputs saved to: {OUTPUTS_DIR}")
    print(f"All model artifacts saved to: {MODELS_DIR}")
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()

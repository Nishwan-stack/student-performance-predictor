"""
feature_engineering.py
------------------------
Creates new, more informative features from the raw columns, then performs
feature selection based on importance scores from a Random Forest model.

FEATURE ENGINEERING RATIONALE
------------------------------
Raw columns often don't capture the full picture. Below we derive features
that combine existing signals into single, more predictive variables:

    1. study_efficiency        = study_hours_per_day * (attendance_percentage / 100)
       -> Captures that studying a lot means little if you rarely attend
          class (and vice versa) — an interaction effect linear models
          can't discover on their own from the raw columns.

    2. screen_time_ratio       = social_media_hours / (study_hours_per_day + 1)
       -> A student who spends more time on social media RELATIVE to
          studying is a stronger signal than social_media_hours alone.

    3. lifestyle_balance_score = sleep_hours + physical_activity_hours - social_media_hours
       -> A simple proxy for a "healthy vs. unhealthy" daily routine.

    4. is_high_achiever_history (binary) = previous_scores >= 75
       -> Flags students with a strong track record; past performance is
          often one of the single best predictors of future performance,
          and thresholding it can help tree models split more cleanly.

    5. support_index = internet_access + extracurricular_activities
                        - part_time_job (as 0/1 encoded values)
       -> A rough combined score of "enabling" vs. "competing" factors for
          study time.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def engineer_features(df):
    """Adds engineered features to the (cleaned, human-readable) DataFrame.
    Expects the raw/clean column names (not yet label-encoded), since some
    derived features use Yes/No categorical logic directly.
    """
    df = df.copy()

    # 1. Study efficiency: rewards students who both study AND attend class
    df["study_efficiency"] = df["study_hours_per_day"] * (df["attendance_percentage"] / 100)

    # 2. Screen time ratio: social media time relative to study time
    #    (+1 in denominator avoids division by zero for non-studiers)
    df["screen_time_ratio"] = df["social_media_hours"] / (df["study_hours_per_day"] + 1)

    # 3. Lifestyle balance score: healthy routine proxy
    df["lifestyle_balance_score"] = (
        df["sleep_hours"] + df["physical_activity_hours"] - df["social_media_hours"]
    )

    # 4. High achiever flag based on historical performance
    df["is_high_achiever_history"] = (df["previous_scores"] >= 75).astype(int)

    # 5. Support index: combines enabling/competing factors
    internet_flag = (df["internet_access"] == "Yes").astype(int)
    extra_flag = (df["extracurricular_activities"] == "Yes").astype(int)
    job_flag = (df["part_time_job"] == "Yes").astype(int)
    df["support_index"] = internet_flag + extra_flag - job_flag

    print("[engineer_features] Added: study_efficiency, screen_time_ratio, "
          "lifestyle_balance_score, is_high_achiever_history, support_index")

    return df


def select_important_features(X, y, top_n=10, n_estimators=200, random_state=42):
    """Fits a quick Random Forest to rank feature importance, then returns
    the top_n most important feature names. This is a common, effective
    feature-selection technique because RF importance scores capture
    non-linear relationships and interactions that a simple correlation
    coefficient would miss.

    Parameters
    ----------
    X : pd.DataFrame  (fully numeric, model-ready features)
    y : pd.Series     (target variable)
    top_n : int       (how many top features to keep)

    Returns
    -------
    selected_features : list of str
    importance_df : pd.DataFrame  (all features ranked by importance)
    """
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
    rf.fit(X, y)

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    selected_features = importance_df["feature"].head(top_n).tolist()

    print(f"[select_important_features] Top {top_n} features:")
    print(importance_df.head(top_n).to_string(index=False))

    return selected_features, importance_df


def explain_feature_importance(importance_df):
    """Prints a plain-English explanation of what feature importance means
    and highlights the top drivers of student performance found in this
    dataset."""
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE EXPLANATION")
    print("=" * 60)
    print(
        "Feature importance (from Random Forest) measures how much each\n"
        "feature reduces prediction error on average, across all trees and\n"
        "splits in the forest. Higher importance = the model relies on that\n"
        "feature more heavily to make accurate predictions.\n"
    )
    top_5 = importance_df.head(5)
    for _, row in top_5.iterrows():
        pct = row["importance"] * 100
        print(f"  - {row['feature']}: {pct:.1f}% relative importance")
    print(
        "\nInterpretation: features at the top of this list are the strongest"
        "\nlevers for predicting (and potentially improving) student"
        "\nperformance — e.g., study habits and past performance typically"
        "\ndominate over demographic factors in this type of dataset."
    )


if __name__ == "__main__":
    import os
    import sys
    base_dir = os.path.dirname(__file__)
    sys.path.append(base_dir)
    from data_preprocessing import (
        preprocess_pipeline, encode_categorical, scale_numerical, TARGET_COL
    )

    csv_path = os.path.join(base_dir, "..", "dataset", "student_performance.csv")
    df_clean, _, _, _ = preprocess_pipeline(csv_path, save_artifacts=False)

    df_engineered = engineer_features(df_clean)

    # Encode + scale the engineered dataframe fresh for feature selection
    df_encoded, _ = encode_categorical(df_engineered, fit=True)
    numeric_cols = df_encoded.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in ["student_id", TARGET_COL]]

    X = df_encoded[numeric_cols]
    y = df_encoded[TARGET_COL]

    selected, importance_df = select_important_features(X, y, top_n=10)
    explain_feature_importance(importance_df)

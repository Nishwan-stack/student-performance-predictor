"""
train_models.py
-----------------
Trains and compares three regression models for predicting student final
exam scores:

    1. Linear Regression      - simple, interpretable baseline
    2. Decision Tree Regressor - captures non-linear relationships
    3. Random Forest Regressor - ensemble of trees, usually best accuracy

For each model we compute:
    - Mean Absolute Error (MAE)
    - Mean Squared Error (MSE)
    - Root Mean Squared Error (RMSE)
    - R² Score
    - 5-fold Cross-Validation R² (mean +/- std)

The best model (by test R²) is saved to models/best_model.pkl for reuse.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_dir = os.path.dirname(__file__)
sys.path.append(base_dir)

from data_preprocessing import preprocess_pipeline, TARGET_COL, ID_COL
from feature_engineering import engineer_features, select_important_features, explain_feature_importance


RANDOM_STATE = 42


def prepare_model_data(df_clean, use_engineered_features=True, top_n_features=10):
    """Takes the cleaned (human-readable) DataFrame, applies feature
    engineering + encoding + scaling, and returns train/test-ready X, y.

    Returns
    -------
    X : pd.DataFrame (selected, model-ready features)
    y : pd.Series
    feature_names : list of str
    importance_df : pd.DataFrame
    """
    from data_preprocessing import encode_categorical, scale_numerical

    df = df_clean.copy()
    if use_engineered_features:
        df = engineer_features(df)

    df_encoded, encoders = encode_categorical(df, fit=True)
    df_scaled, scaler = scale_numerical(df_encoded, fit=True)

    feature_cols = [c for c in df_scaled.columns if c not in [ID_COL, TARGET_COL]]
    X_full = df_scaled[feature_cols]
    y = df_scaled[TARGET_COL]

    selected_features, importance_df = select_important_features(
        X_full, y, top_n=top_n_features
    )
    X = X_full[selected_features]

    return X, y, selected_features, importance_df, encoders, scaler


def train_and_evaluate_models(X, y, test_size=0.2, cv_folds=5):
    """Trains Linear Regression, Decision Tree, and Random Forest models,
    evaluates each with hold-out test metrics + cross-validation, and
    returns a results summary plus the fitted models and test predictions
    (for later visualization).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=6, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    results = []
    fitted_models = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # 5-fold cross-validation on the full dataset (X, y) for a more
        # robust estimate of generalization performance than a single
        # train/test split.
        cv_scores = cross_val_score(model, X, y, cv=cv_folds, scoring="r2")

        results.append({
            "Model": name,
            "MAE": round(mae, 3),
            "MSE": round(mse, 3),
            "RMSE": round(rmse, 3),
            "R2 Score": round(r2, 4),
            "CV R2 Mean": round(cv_scores.mean(), 4),
            "CV R2 Std": round(cv_scores.std(), 4),
        })

        fitted_models[name] = model
        predictions[name] = {"y_test": y_test, "y_pred": y_pred}

        print(f"\n[{name}]")
        print(f"  MAE:  {mae:.3f}")
        print(f"  MSE:  {mse:.3f}")
        print(f"  RMSE: {rmse:.3f}")
        print(f"  R2 Score (test): {r2:.4f}")
        print(f"  Cross-Val R2 ({cv_folds}-fold): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    results_df = pd.DataFrame(results).sort_values("R2 Score", ascending=False).reset_index(drop=True)
    return results_df, fitted_models, predictions, (X_train, X_test, y_train, y_test)


def save_best_model(results_df, fitted_models, models_dir="models"):
    """Identifies the best model by test R2 and saves it to disk."""
    os.makedirs(models_dir, exist_ok=True)
    best_model_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]

    path = os.path.join(models_dir, "best_model.pkl")
    joblib.dump(best_model, path)
    print(f"\n[save_best_model] Best model: {best_model_name} -> saved to {path}")

    # Also save all models for comparison/reuse
    for name, model in fitted_models.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(models_dir, f"{safe_name}.pkl"))

    return best_model_name, best_model


if __name__ == "__main__":
    csv_path = os.path.join(base_dir, "..", "dataset", "student_performance.csv")
    models_dir = os.path.join(base_dir, "..", "models")

    df_clean, _, _, _ = preprocess_pipeline(csv_path, save_artifacts=True, artifacts_dir=models_dir)

    X, y, selected_features, importance_df, encoders, scaler = prepare_model_data(df_clean)
    explain_feature_importance(importance_df)

    print("\n" + "=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)
    results_df, fitted_models, predictions, split_data = train_and_evaluate_models(X, y)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(results_df.to_string(index=False))

    best_name, best_model = save_best_model(results_df, fitted_models, models_dir=models_dir)

    # Persist selected feature list for consistent inference later
    joblib.dump(selected_features, os.path.join(models_dir, "selected_features.pkl"))
    joblib.dump(importance_df, os.path.join(models_dir, "feature_importance.pkl"))
    results_df.to_csv(os.path.join(base_dir, "..", "outputs", "model_comparison.csv"), index=False)
    print(f"\nResults saved to outputs/model_comparison.csv")

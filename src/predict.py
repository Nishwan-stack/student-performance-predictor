"""
predict.py
-----------
Loads the saved model + preprocessing artifacts (encoders, scaler, selected
features) and uses them to predict the final_score for NEW student records
that were not part of training.

This demonstrates how the trained pipeline would be used in a real
application (e.g. behind an API endpoint or a simple form).

Usage:
    python src/predict.py
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np

base_dir = os.path.dirname(__file__)
sys.path.append(base_dir)

from feature_engineering import engineer_features
from data_preprocessing import CATEGORICAL_COLS, NUMERICAL_COLS

MODELS_DIR = os.path.join(base_dir, "..", "models")


def load_artifacts(models_dir=MODELS_DIR):
    """Loads all the pieces needed to score new data with the trained
    pipeline: the best model, label encoders, scaler, and the list of
    selected feature names (in the exact order the model expects)."""
    model = joblib.load(os.path.join(models_dir, "best_model.pkl"))
    encoders = joblib.load(os.path.join(models_dir, "label_encoders.pkl"))
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    selected_features = joblib.load(os.path.join(models_dir, "selected_features.pkl"))
    return model, encoders, scaler, selected_features


def predict_new_students(new_data: pd.DataFrame, models_dir=MODELS_DIR):
    """Runs new student records through the exact same preprocessing +
    feature engineering steps used during training, then returns predicted
    final scores.

    Parameters
    ----------
    new_data : pd.DataFrame
        Raw student records with the same raw columns as the training CSV
        (excluding final_score, which is what we're predicting).

    Returns
    -------
    pd.Series of predicted final scores, aligned to new_data's index.
    """
    model, encoders, scaler, selected_features = load_artifacts(models_dir)

    df = new_data.copy()

    # 1. Feature engineering (same derived features as training)
    df = engineer_features(df)

    # 2. Encode categorical columns using the FITTED encoders (fit=False so
    #    we don't accidentally refit / leak new categories into the encoder)
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = encoders[col]
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    # 3. Scale numerical columns using the FITTED scaler
    cols_present = [c for c in NUMERICAL_COLS if c in df.columns]
    df[cols_present] = scaler.transform(df[cols_present])

    # 4. Select only the features the model was trained on, in the right order
    X_new = df[selected_features]

    # 5. Predict
    predictions = model.predict(X_new)
    return pd.Series(predictions, index=new_data.index, name="predicted_final_score")


if __name__ == "__main__":
    # Example: a few new hypothetical students to score
    sample_students = pd.DataFrame([
        {
            "gender": "Female", "school_type": "Private",
            "parental_education": "Masters", "family_income_level": "High",
            "internet_access": "Yes", "extracurricular_activities": "Yes",
            "part_time_job": "No", "study_hours_per_day": 5.5,
            "attendance_percentage": 95, "sleep_hours": 7.5,
            "social_media_hours": 1.5, "physical_activity_hours": 1.0,
            "number_of_siblings": 1, "previous_scores": 88,
        },
        {
            "gender": "Male", "school_type": "Public",
            "parental_education": "High School", "family_income_level": "Low",
            "internet_access": "No", "extracurricular_activities": "No",
            "part_time_job": "Yes", "study_hours_per_day": 1.5,
            "attendance_percentage": 65, "sleep_hours": 6.0,
            "social_media_hours": 4.5, "physical_activity_hours": 0.5,
            "number_of_siblings": 3, "previous_scores": 52,
        },
    ])

    preds = predict_new_students(sample_students)
    print("\nPredicted final scores for new students:")
    for i, score in preds.items():
        print(f"  Student {i + 1}: predicted final_score = {score:.2f}")

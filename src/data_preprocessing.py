"""
data_preprocessing.py
----------------------
Handles all data loading and cleaning steps for the Student Performance
Predictor project:

    1. Load dataset from CSV
    2. Handle missing values
    3. Remove duplicate rows
    4. Encode categorical variables
    5. Scale numerical features

Each function is intentionally kept small and single-purpose so it can be
unit-tested or reused independently (e.g. in a notebook or an API).
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

# Columns that are categorical (text-based) and need encoding
CATEGORICAL_COLS = [
    "gender",
    "school_type",
    "parental_education",
    "family_income_level",
    "internet_access",
    "extracurricular_activities",
    "part_time_job",
]

# Columns that are numerical and may benefit from scaling
NUMERICAL_COLS = [
    "study_hours_per_day",
    "attendance_percentage",
    "sleep_hours",
    "social_media_hours",
    "physical_activity_hours",
    "number_of_siblings",
    "previous_scores",
]

TARGET_COL = "final_score"
ID_COL = "student_id"


def load_data(csv_path):
    """Loads the raw CSV into a pandas DataFrame.

    Parameters
    ----------
    csv_path : str
        Path to the student performance CSV file.

    Returns
    -------
    pd.DataFrame
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Run src/generate_dataset.py first, or place your own CSV there."
        )
    df = pd.read_csv(csv_path)
    print(f"[load_data] Loaded {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def handle_missing_values(df):
    """Fills missing values using sensible strategies per column type:
       - Numerical columns  -> median (robust to outliers, unlike mean)
       - Categorical columns -> mode (most frequent category)

    Median/mode imputation is chosen over dropping rows because dropping
    would throw away otherwise-valid information from other columns in the
    same row, and our missingness rate here is low (~2-4% per column).
    """
    df = df.copy()
    missing_before = df.isnull().sum().sum()

    for col in NUMERICAL_COLS:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)

    missing_after = df.isnull().sum().sum()
    print(f"[handle_missing_values] Filled {missing_before - missing_after} missing values.")
    return df


def remove_duplicates(df):
    """Removes exact duplicate rows (ignoring student_id, since two
    genuinely different students could coincidentally share every other
    feature value — but a duplicated student_id + identical row is almost
    certainly a data-entry duplicate)."""
    df = df.copy()
    before = len(df)

    # Drop duplicates based on all columns except the ID (since IDs are
    # supposed to be unique per student, but duplicated entries may have
    # been assigned the same ID or been re-inserted).
    dedup_cols = [c for c in df.columns if c != ID_COL]
    df = df.drop_duplicates(subset=dedup_cols, keep="first")

    after = len(df)
    print(f"[remove_duplicates] Removed {before - after} duplicate rows.")
    return df.reset_index(drop=True)


def encode_categorical(df, encoders=None, fit=True):
    """Label-encodes categorical columns.

    We use LabelEncoder (ordinal integer encoding) rather than one-hot
    encoding here because:
      - Tree-based models (Decision Tree, Random Forest) handle ordinal-
        encoded categories natively and efficiently.
      - It keeps the feature count small and interpretable for this
        educational project.
    (For linear models, one-hot encoding is technically more "correct" for
    nominal categories, but we keep a single consistent encoding scheme
    across models for simplicity and a fair comparison. This is called out
    in the README as a possible extension.)

    Parameters
    ----------
    df : pd.DataFrame
    encoders : dict or None
        Existing fitted LabelEncoders to reuse (for transforming new/test
        data consistently). If None and fit=True, new encoders are created.
    fit : bool
        Whether to fit new encoders (True for training data) or just apply
        existing ones (False for new/unseen data).

    Returns
    -------
    df_encoded : pd.DataFrame
    encoders : dict of {column_name: fitted LabelEncoder}
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # Handle unseen categories gracefully by mapping to the most
            # frequent class seen during training.
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    print(f"[encode_categorical] Encoded columns: {CATEGORICAL_COLS}")
    return df, encoders


def scale_numerical(df, scaler=None, fit=True):
    """Scales numerical features using StandardScaler (zero mean, unit
    variance). Scaling matters most for Linear Regression (features on
    very different scales can bias coefficient magnitudes); tree-based
    models are scale-invariant but scaling doesn't hurt them either, so we
    apply it uniformly for a clean, consistent pipeline.

    Parameters
    ----------
    df : pd.DataFrame
    scaler : sklearn StandardScaler or None
    fit : bool
        True to fit a new scaler (training data), False to reuse an
        existing fitted scaler (test/new data).

    Returns
    -------
    df_scaled : pd.DataFrame
    scaler : fitted StandardScaler
    """
    df = df.copy()
    cols_present = [c for c in NUMERICAL_COLS if c in df.columns]

    if fit or scaler is None:
        scaler = StandardScaler()
        df[cols_present] = scaler.fit_transform(df[cols_present])
    else:
        df[cols_present] = scaler.transform(df[cols_present])

    print(f"[scale_numerical] Scaled columns: {cols_present}")
    return df, scaler


def preprocess_pipeline(csv_path, save_artifacts=True, artifacts_dir="models"):
    """Runs the full preprocessing pipeline end-to-end and optionally saves
    the fitted encoders/scaler so they can be reused later for inference on
    new data (important for production consistency).

    Returns
    -------
    df_clean : pd.DataFrame
        Cleaned but NOT yet encoded/scaled (useful for EDA, which reads
        better with real category names and raw numbers).
    df_model_ready : pd.DataFrame
        Fully encoded + scaled DataFrame ready for model training.
    encoders : dict
    scaler : StandardScaler
    """
    df = load_data(csv_path)
    df = handle_missing_values(df)
    df = remove_duplicates(df)

    df_clean = df.copy()  # kept human-readable for EDA

    df_encoded, encoders = encode_categorical(df, fit=True)
    df_model_ready, scaler = scale_numerical(df_encoded, fit=True)

    if save_artifacts:
        os.makedirs(artifacts_dir, exist_ok=True)
        joblib.dump(encoders, os.path.join(artifacts_dir, "label_encoders.pkl"))
        joblib.dump(scaler, os.path.join(artifacts_dir, "scaler.pkl"))
        print(f"[preprocess_pipeline] Saved encoders/scaler to {artifacts_dir}/")

    return df_clean, df_model_ready, encoders, scaler


if __name__ == "__main__":
    # Allow running this file directly for a quick sanity check
    base_dir = os.path.dirname(__file__)
    csv_path = os.path.join(base_dir, "..", "dataset", "student_performance.csv")
    df_clean, df_ready, encoders, scaler = preprocess_pipeline(
        csv_path, artifacts_dir=os.path.join(base_dir, "..", "models")
    )
    print("\nCleaned data sample:")
    print(df_clean.head())
    print("\nModel-ready data sample:")
    print(df_ready.head())

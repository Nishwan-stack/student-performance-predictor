"""
generate_dataset.py
--------------------
Generates a realistic, synthetic 'Student Performance' dataset and saves it
to dataset/student_performance.csv

WHY A GENERATED DATASET?
This project ships with a synthetic dataset that mimics the structure of the
well-known "Student Performance" datasets (e.g. UCI / Kaggle versions) so the
entire pipeline runs end-to-end out of the box. If you have your own CSV
(e.g. the UCI Student Performance Dataset or a Kaggle "Student Study Hours"
dataset), simply replace dataset/student_performance.csv with your file,
keeping (or remapping) the column names used below — the rest of the
pipeline will work unchanged.

The generation process deliberately injects:
  - Realistic correlations (e.g. study_hours -> scores, attendance -> scores)
  - Some noise/randomness (real students don't follow a perfect formula)
  - A few missing values (to demonstrate missing-value handling)
  - A few duplicate rows (to demonstrate de-duplication)
  - Both numerical and categorical columns (to demonstrate encoding)
"""

import numpy as np
import pandas as pd
import os

# Reproducibility: fixing the random seed means anyone re-running this
# script gets the exact same dataset.
np.random.seed(42)

N_STUDENTS = 1000  # number of student records to generate


def generate_student_data(n=N_STUDENTS):
    """Builds a DataFrame of synthetic student records with realistic
    relationships between study habits/background and exam performance."""

    student_id = np.arange(1, n + 1)

    # --- Demographic / categorical features ---
    gender = np.random.choice(["Male", "Female"], size=n)
    parental_education = np.random.choice(
        ["High School", "Bachelors", "Masters", "PhD"],
        size=n,
        p=[0.35, 0.35, 0.22, 0.08],
    )
    internet_access = np.random.choice(["Yes", "No"], size=n, p=[0.8, 0.2])
    extracurricular = np.random.choice(["Yes", "No"], size=n, p=[0.45, 0.55])
    part_time_job = np.random.choice(["Yes", "No"], size=n, p=[0.25, 0.75])
    school_type = np.random.choice(["Public", "Private"], size=n, p=[0.65, 0.35])

    # --- Numerical / behavioral features ---
    study_hours_per_day = np.clip(np.random.normal(3.5, 1.5, n), 0, 10)
    attendance_percentage = np.clip(np.random.normal(85, 10, n), 40, 100)
    sleep_hours = np.clip(np.random.normal(7, 1.2, n), 3, 10)
    previous_scores = np.clip(np.random.normal(70, 15, n), 0, 100)
    social_media_hours = np.clip(np.random.normal(2.5, 1.3, n), 0, 8)
    physical_activity_hours = np.clip(np.random.normal(1.2, 0.8, n), 0, 5)
    number_of_siblings = np.random.poisson(1.5, n)
    family_income_level = np.random.choice(
        ["Low", "Medium", "High"], size=n, p=[0.3, 0.5, 0.2]
    )

    # --- Target variable construction ---
    # We build the final exam score as a weighted combination of the features
    # above (mirroring real-world effects), plus random noise. This ensures
    # the ML models trained later actually have real signal to learn from.
    parental_education_score = pd.Series(parental_education).map(
        {"High School": 0, "Bachelors": 1, "Masters": 2, "PhD": 3}
    ).values

    base_score = (
        study_hours_per_day * 6.0
        + attendance_percentage * 0.35
        + previous_scores * 0.25
        + sleep_hours * 1.2
        + parental_education_score * 2.0
        - social_media_hours * 1.8
        + physical_activity_hours * 0.8
        - (part_time_job == "Yes").astype(int) * 3.5
        + (internet_access == "Yes").astype(int) * 2.0
        + (extracurricular == "Yes").astype(int) * 1.0
    )

    noise = np.random.normal(0, 6, n)
    final_score = base_score + noise

    # Rescale/clip to a realistic 0-100 exam score range
    final_score = np.clip(final_score, 0, 100)

    df = pd.DataFrame({
        "student_id": student_id,
        "gender": gender,
        "school_type": school_type,
        "parental_education": parental_education,
        "family_income_level": family_income_level,
        "internet_access": internet_access,
        "extracurricular_activities": extracurricular,
        "part_time_job": part_time_job,
        "study_hours_per_day": study_hours_per_day.round(2),
        "attendance_percentage": attendance_percentage.round(2),
        "sleep_hours": sleep_hours.round(2),
        "social_media_hours": social_media_hours.round(2),
        "physical_activity_hours": physical_activity_hours.round(2),
        "number_of_siblings": number_of_siblings,
        "previous_scores": previous_scores.round(2),
        "final_score": final_score.round(2),
    })

    return df


def inject_data_quality_issues(df):
    """Injects missing values and duplicate rows so the cleaning stage of the
    pipeline has real work to do (mirrors real-world messy data)."""

    df = df.copy()

    # Randomly null out ~3% of values in a few columns
    for col in ["attendance_percentage", "sleep_hours", "parental_education",
                "study_hours_per_day", "previous_scores"]:
        mask = np.random.rand(len(df)) < 0.03
        df.loc[mask, col] = np.nan

    # Duplicate ~1.5% of rows and append them (simulates data-entry duplication)
    n_dupes = int(len(df) * 0.015)
    dupes = df.sample(n=n_dupes, random_state=1)
    df = pd.concat([df, dupes], ignore_index=True)

    # Shuffle rows so duplicates aren't obviously clustered at the end
    df = df.sample(frac=1, random_state=7).reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = generate_student_data()
    df = inject_data_quality_issues(df)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "student_performance.csv")
    df.to_csv(out_path, index=False)

    print(f"Dataset generated: {out_path}")
    print(f"Shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

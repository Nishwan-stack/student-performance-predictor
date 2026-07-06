# 🎓 Student Performance Predictor

A complete, end-to-end Machine Learning project that predicts a student's
final exam score from study habits, lifestyle, and background factors —
built with **Python, Pandas, Scikit-learn, Matplotlib, and Seaborn**.

This project is designed as both a **working predictor** and a **learning
reference** for the full ML workflow: data cleaning → EDA → feature
engineering → model training → evaluation → visualization.

---

## 📁 Project Structure

```
student-performance-predictor/
│
├── dataset/
│   └── student_performance.csv       # Raw dataset (see "Dataset" section)
│
├── notebooks/
│   └── student_performance_analysis.ipynb   # Interactive walkthrough of the full pipeline
│
├── src/
│   ├── generate_dataset.py           # Generates the synthetic dataset (optional/reference)
│   ├── data_preprocessing.py         # Loading, cleaning, encoding, scaling
│   ├── eda.py                        # Exploratory Data Analysis + charts
│   ├── feature_engineering.py        # Derived features + feature selection
│   ├── train_models.py               # Trains & evaluates all 3 regression models
│   ├── visualize_results.py          # Actual vs Predicted, feature importance charts
│   ├── predict.py                    # Score brand-new/unseen student records
│   └── main.py                       # Runs the ENTIRE pipeline end-to-end
│
├── models/                           # Saved trained models + encoders/scaler (generated)
│   ├── best_model.pkl
│   ├── linear_regression.pkl
│   ├── decision_tree_regressor.pkl
│   ├── random_forest_regressor.pkl
│   ├── label_encoders.pkl
│   ├── scaler.pkl
│   ├── selected_features.pkl
│   └── feature_importance.pkl
│
├── outputs/                          # Generated charts, reports, comparison tables
│   ├── correlation_heatmap.png
│   ├── feature_relationships.png
│   ├── score_distribution.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   ├── model_comparison.csv
│   └── summary_report.txt
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Explanation

The pipeline ships with a **synthetic but realistically-constructed**
dataset (`dataset/student_performance.csv`, 1000 clean rows after
processing) so the entire project runs out of the box without needing an
external download. It mimics the structure of popular public "Student
Performance" datasets (UCI / Kaggle style).

**Note:** if you have a real dataset (e.g. the UCI Student Performance
Dataset or a Kaggle CSV), just replace `dataset/student_performance.csv`
with your file, keeping/remapping the column names below — the rest of the
pipeline works unchanged. You can also regenerate the synthetic version any
time with `python src/generate_dataset.py`.

### Columns

| Column | Type | Description |
|---|---|---|
| `student_id` | int | Unique student identifier |
| `gender` | categorical | Male / Female |
| `school_type` | categorical | Public / Private |
| `parental_education` | categorical | High School / Bachelors / Masters / PhD |
| `family_income_level` | categorical | Low / Medium / High |
| `internet_access` | categorical | Yes / No |
| `extracurricular_activities` | categorical | Yes / No |
| `part_time_job` | categorical | Yes / No |
| `study_hours_per_day` | numerical | Average daily study hours |
| `attendance_percentage` | numerical | Class attendance % |
| `sleep_hours` | numerical | Average nightly sleep hours |
| `social_media_hours` | numerical | Daily social media usage (hours) |
| `physical_activity_hours` | numerical | Daily physical activity (hours) |
| `number_of_siblings` | numerical | Number of siblings |
| `previous_scores` | numerical | Prior exam score (0–100) |
| `final_score` | numerical | **Target variable** — final exam score (0–100) |

The generator deliberately injects **missing values (~2–4% per column)**
and **duplicate rows (~1.5%)** so the cleaning stage of the pipeline has
real, visible work to do — just like a real-world messy dataset.

---

## 🧹 1. Data Processing (`data_preprocessing.py`)

- **Loading**: reads the CSV with pandas, validates the file exists.
- **Missing values**: numerical columns → filled with **median** (robust to
  outliers); categorical columns → filled with **mode** (most frequent
  category).
- **Duplicates**: removed via `drop_duplicates` (ignoring `student_id`,
  since duplicated entries may share an ID or not).
- **Encoding**: categorical columns are **Label Encoded** (chosen for
  compatibility with tree-based models and to keep feature count compact;
  see "Design Decisions" below).
- **Scaling**: numerical columns are standardized with `StandardScaler`
  (zero mean, unit variance) — most impactful for Linear Regression.

---

## 🔍 2. Exploratory Data Analysis (`eda.py`)

Generates:
- **Dataset overview**: shape, dtypes, non-null counts (`df.info()`)
- **Statistical summary**: `df.describe()` + categorical value counts
- **Correlation heatmap**: `outputs/correlation_heatmap.png`
- **Feature relationship scatter plots**: `outputs/feature_relationships.png`
- **Score distribution** (histogram, boxplot, by-gender comparison):
  `outputs/score_distribution.png`

---

## 🛠️ 3. Feature Engineering (`feature_engineering.py`)

Five new features are derived from the raw columns to capture
relationships a model can't infer from raw columns alone:

| Feature | Formula | Why it helps |
|---|---|---|
| `study_efficiency` | `study_hours_per_day × (attendance_percentage / 100)` | Studying a lot means little without attending class, and vice versa — this captures the interaction. |
| `screen_time_ratio` | `social_media_hours / (study_hours_per_day + 1)` | Social media time *relative to* study time is more informative than either alone. |
| `lifestyle_balance_score` | `sleep_hours + physical_activity_hours − social_media_hours` | Simple proxy for a healthy vs. unhealthy daily routine. |
| `is_high_achiever_history` | `1 if previous_scores ≥ 75 else 0` | Flags a strong track record; past performance is often the single best predictor of future performance. |
| `support_index` | `internet_access + extracurricular − part_time_job` (as 0/1) | Combines "enabling" vs. "competing" factors for study time. |

**Feature selection** uses a Random Forest's built-in feature importances
to rank all features and keep the top 10 — this captures non-linear
relationships and interactions that a simple correlation coefficient would
miss.

### Feature Importance Results (from this run)

```
study_efficiency           56.1%
previous_scores            11.4%
lifestyle_balance_score     5.8%
study_hours_per_day         4.2%
screen_time_ratio           4.0%
attendance_percentage       3.8%
sleep_hours                 2.9%
social_media_hours          2.7%
physical_activity_hours     2.6%
number_of_siblings          1.2%
```

The engineered `study_efficiency` feature dominates — strong validation
that combining study hours with attendance captures more signal than
either raw column alone.

---

## 🤖 4. Machine Learning Models (`train_models.py`)

Three regression models are trained and fairly compared on an identical
80/20 train/test split:

1. **Linear Regression** — simple, interpretable baseline; assumes linear
   relationships between features and target.
2. **Decision Tree Regressor** (`max_depth=6, min_samples_leaf=5`) —
   captures non-linear splits, easy to visualize/interpret, but prone to
   overfitting/instability on its own.
3. **Random Forest Regressor** (`n_estimators=200, max_depth=10,
   min_samples_leaf=3`) — an ensemble of many decision trees; typically
   more robust and accurate than a single tree.

---

## 📈 5. Evaluation Results (this run)

| Model | MAE | MSE | RMSE | R² Score | CV R² Mean ± Std |
|---|---|---|---|---|---|
| **Linear Regression** | **5.041** | **40.499** | **6.364** | **0.6859** | 0.6859 ± 0.0405 |
| Random Forest Regressor | 5.884 | 54.555 | 7.386 | 0.5769 | 0.6471 ± 0.0362 |
| Decision Tree Regressor | 7.056 | 76.409 | 8.741 | 0.4074 | 0.5195 ± 0.0451 |

*(Your exact numbers may vary slightly by ±0.01–0.05 depending on your
scikit-learn version and random seed behavior, but the ranking and overall
pattern should hold.)*

**Metrics explained:**
- **MAE** (Mean Absolute Error): average absolute prediction error, in
  score points. Easy to interpret directly.
- **MSE / RMSE**: penalize larger errors more heavily than MAE; RMSE is in
  the same units as the target (score points).
- **R² Score**: proportion of variance in `final_score` explained by the
  model (1.0 = perfect fit, 0.0 = no better than predicting the mean).
- **5-fold Cross-Validation**: the model is retrained and tested 5 times on
  different data splits — a more robust estimate of how well it will
  generalize to unseen data than a single train/test split.

**Why did Linear Regression win here?** Because the synthetic target
(`final_score`) was constructed as a largely **additive, near-linear**
combination of the input features (plus noise) — which is exactly the
assumption Linear Regression makes. This is a useful, realistic lesson:
*more complex models are not automatically better* — they need enough
non-linear structure or interaction complexity in the data to earn their
extra complexity. On a real-world dataset with messier, non-linear
relationships, Random Forest often overtakes Linear Regression. Try
swapping in your own real dataset and re-running to see this in action.

---

## 🖼️ 6. Visualizations (`visualize_results.py`)

- **`outputs/actual_vs_predicted.png`** — scatter plot of actual vs.
  predicted scores for all 3 models side by side, with a "perfect
  prediction" diagonal reference line.
- **`outputs/feature_importance.png`** — horizontal bar chart of the top 10
  most important features (from Random Forest).
- **`outputs/model_comparison.png`** — bar charts comparing R² and MAE
  across all 3 models.
- **`outputs/correlation_heatmap.png`** and **`outputs/feature_relationships.png`**
  — from the EDA stage.

---

## ⚙️ Design Decisions Worth Knowing

- **Label Encoding vs. One-Hot Encoding**: this project uses Label Encoding
  for simplicity and because it works natively with tree-based models.
  For a production Linear Regression model specifically, One-Hot Encoding
  is technically more correct for nominal (unordered) categories — this is
  a good exercise to try as an extension (see below).
- **StandardScaler applied uniformly**: tree-based models are scale-
  invariant, but scaling is applied to all models uniformly for pipeline
  consistency; it doesn't hurt tree models and is essential for Linear
  Regression.
- **Median/Mode imputation** was chosen over dropping rows with missing
  values, to avoid throwing away otherwise-valid data from other columns in
  the same row.

---

## 🚀 Step-by-Step Execution Guide

### 1. Set up your environment

```bash
# (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. (Optional) Regenerate the dataset

The dataset is already included, but you can regenerate a fresh synthetic
version any time:

```bash
python src/generate_dataset.py
```

### 3. Run the full pipeline (recommended — does everything in one go)

```bash
python src/main.py
```

This will:
1. Check/generate the dataset
2. Clean the data (missing values, duplicates)
3. Run full EDA and save charts to `outputs/`
4. Engineer features and select the top 10 by importance
5. Train all 3 models and evaluate them (MAE, MSE, RMSE, R², CV)
6. Save the best model + all models to `models/`
7. Generate all evaluation visualizations to `outputs/`
8. Write a `summary_report.txt` with the full run results

### 4. Or run individual stages separately

```bash
python src/data_preprocessing.py     # Just cleaning
python src/eda.py                    # Just EDA + charts
python src/feature_engineering.py    # Just feature engineering + importance
python src/train_models.py           # Just model training + evaluation
python src/visualize_results.py      # Just the evaluation charts
```

### 5. Predict on new/unseen students

```bash
python src/predict.py
```

Edit the `sample_students` DataFrame inside `src/predict.py` (or import
`predict_new_students()` into your own script) to score your own student
records using the exact same preprocessing pipeline used during training.

### 6. Explore interactively in Jupyter

```bash
jupyter notebook notebooks/student_performance_analysis.ipynb
```

---

## 🔧 Possible Extensions

- Add `GradientBoostingRegressor` or `XGBoost`/`LightGBM` for potentially
  higher accuracy.
- Hyperparameter tuning via `GridSearchCV` / `RandomizedSearchCV`.
- Switch to One-Hot Encoding for Linear Regression specifically (via
  `ColumnTransformer` + `Pipeline`).
- Wrap `predict.py` in a Flask/FastAPI endpoint for a real web-facing
  predictor.
- Swap in a real-world dataset (e.g. UCI Student Performance Dataset) to
  see how model rankings change with real, messier, non-linear data.

---

## 📦 Requirements

See `requirements.txt`:

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
jupyter>=1.0.0
```

---

## 📝 License / Usage

This is an educational project template — feel free to adapt, extend, and
reuse it for coursework, portfolios, or as a starting point for a real
student-analytics application.

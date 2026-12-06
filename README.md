# Student Performance - Data Engineering and Visualization Capstone

A complete workflow that takes raw student survey data, cleans and validates it,
explores it with charts, creates new features, builds a reusable preprocessing
pipeline, tracks model experiments and shows the results in a dashboard.

**Problem:** Colleges want to find students who may fail early, so that they can
get help. This project uses attendance, study habits and other details to
understand what affects marks and to predict whether a student will **Pass or Fail**.

> **Note about the data:** A real college database is private, so the dataset
> is **simulated** by `step1_acquire_data.py` (600 students). Dirty data
> (missing values, duplicates, wrong entries) was added on purpose so that cleaning
> and validation have real work to do. The patterns found in the data come from
> how it was generated, so they should not be treated as findings about real students.

## Project structure

```
student-performance-capstone/
├── data/
│   ├── raw/                 students_raw.csv (dirty data)
│   └── processed/           students_clean.csv, students_ml_ready.csv, students_ml_encoded.csv
├── sample_data/             students_sample.csv (50 rows)
├── src/
│   ├── config.py            paths and settings
│   ├── step1_acquire_data.py
│   ├── step2_clean_data.py
│   ├── step3_validate_data.py
│   ├── preprocessing.py     feature engineering + reusable pipeline
│   ├── step4_feature_engineering.py
│   ├── step5_eda_charts.py
│   ├── step6_train_models.py
│   ├── step7_dashboard.py
│   └── predict.py           uses the exported model
├── notebooks/01_eda.ipynb   EDA notebook
├── models/best_model.joblib exported model (preprocessing + model)
├── experiments/             experiment_log.csv, test_predictions.csv
├── outputs/                 charts, dashboard.html, validation_report.txt
├── tests/test_pipeline.py   10 tests
├── docs/screenshots/        dashboard screenshots
├── run_all.py               runs everything
└── requirements.txt
```

## How to run (execution steps)

1. Install Python 3.9 or newer.
2. Open a terminal in the project folder and install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Run the whole project with one command:
   ```
   python run_all.py
   ```
   Or run the steps one by one:
   ```
   cd src
   python step1_acquire_data.py
   python step2_clean_data.py
   python step3_validate_data.py
   python step4_feature_engineering.py
   python step5_eda_charts.py
   python step6_train_models.py
   python step7_dashboard.py
   python predict.py
   ```
4. Open `outputs/dashboard.html` in a browser to see the dashboard.
5. Open `notebooks/01_eda.ipynb` in Jupyter to see the EDA (run step 3 first).
6. Run the tests:
   ```
   pytest tests/
   ```

## What each step does

| Step | Script | Output |
|------|--------|--------|
| 1. Acquisition | `step1_acquire_data.py` | `data/raw/students_raw.csv` (612 rows) |
| 2. Cleaning | `step2_clean_data.py` | `data/processed/students_clean.csv` (600 rows) |
| 3. Validation | `step3_validate_data.py` | `outputs/validation_report.txt` (13 rules) |
| 4. Feature engineering | `step4_feature_engineering.py` | `students_ml_ready.csv`, `students_ml_encoded.csv` |
| 5. EDA and charts | `step5_eda_charts.py` | 8 charts in `outputs/charts/` |
| 6. Model training | `step6_train_models.py` | `models/best_model.joblib`, `experiments/experiment_log.csv` |
| 7. Dashboard | `step7_dashboard.py` | `outputs/dashboard.html` |

**Cleaning:** removes 12 duplicate rows, makes text consistent (`MALE` -> `Male`),
turns impossible values (attendance 250, age -1) into missing values, fills missing
numbers with the median and missing text with the most common value.

**Features added:** `attendance_x_study`, `study_per_sleep`, `study_level` (Low/Medium/High).

**Reusable pipeline:** `preprocessing.py` has `add_features()` and `build_preprocessor()`.
The same code is used for training and prediction. The exported model contains the
whole pipeline, so new raw data can be given directly to it.

**Data leakage:** `final_marks` is not given to the models because `result` is made from it.

## Results

6 experiments were tracked (80/20 train-test split, 120 test students):

| Model | Parameters | Accuracy | F1 |
|-------|-----------|----------|----|
| Logistic Regression | C=1.0 | 0.875 | 0.912 |
| **Logistic Regression** | **C=0.1** | **0.883** | **0.920** |
| Decision Tree | max_depth=3 | 0.783 | 0.845 |
| Decision Tree | max_depth=6 | 0.775 | 0.849 |
| Random Forest | 100 trees, depth 5 | 0.817 | 0.879 |
| Random Forest | 200 trees, depth 8 | 0.833 | 0.889 |

The best model is Logistic Regression (C=0.1). The most useful features are assignments
submitted, previous marks and attendance. Since the data is simulated, these numbers
only show that the workflow works.

## Limitations

- Data is simulated, not from real students.
- Only 600 rows and one train-test split, so the scores can change with another split.
- Only the pass/fail result is predicted, not the exact marks.

## Libraries used

pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, pytest, jupyter

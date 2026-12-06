# test_pipeline.py
# Simple tests for the project. Run with:   pytest tests/

import os
import sys
import numpy as np
import pandas as pd

# so that python can find the src folder
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from step2_clean_data import clean_data
from step3_validate_data import validate
from preprocessing import add_features, build_preprocessor
from config import NUMBER_COLUMNS, CATEGORY_COLUMNS


def small_dirty_data():
    """A tiny dataframe with known mistakes."""
    return pd.DataFrame({
        "student_id": [1, 2, 3, 3, 4],
        "gender": ["MALE", "female", "Male", "Male", "Female"],
        "age": [19, -1, 20, 20, 21],
        "course": ["bca", "BBA", "bcom", "bcom", "BSc"],
        "attendance_percent": [80, 150, np.nan, np.nan, 70],
        "study_hours_per_day": [3.0, 2.0, 24, 24, np.nan],
        "previous_marks": [60, 55, 70, 70, 65],
        "assignments_submitted": [8, 5, 9, 9, 6],
        "internet_access": ["Yes", "No", "Yes", "Yes", np.nan],
        "part_time_job": ["no", "Yes", "No", "No", "yes"],
        "sleep_hours": [7, 6, 8, 8, np.nan],
        "final_marks": [70, 35, 80, 80, 50],
    })


def test_duplicates_are_removed():
    clean = clean_data(small_dirty_data())
    assert len(clean) == 4


def test_no_missing_values_after_cleaning():
    clean = clean_data(small_dirty_data())
    assert clean.isnull().sum().sum() == 0


def test_text_is_consistent():
    clean = clean_data(small_dirty_data())
    assert set(clean["gender"]) <= {"Male", "Female"}
    assert set(clean["course"]) <= {"BCA", "BBA", "BCom", "BSc"}


def test_wrong_values_are_fixed():
    clean = clean_data(small_dirty_data())
    assert clean["attendance_percent"].max() <= 100
    assert clean["age"].min() >= 15
    assert clean["study_hours_per_day"].max() <= 16


def test_result_column_is_correct():
    clean = clean_data(small_dirty_data())
    # student with 35 marks should Fail, 70 marks should Pass
    assert clean.loc[clean["final_marks"] == 35, "result"].iloc[0] == "Fail"
    assert clean.loc[clean["final_marks"] == 70, "result"].iloc[0] == "Pass"


def test_validation_passes_on_clean_data():
    clean = clean_data(small_dirty_data())
    for name, ok in validate(clean):
        assert ok, name


def test_validation_catches_bad_data():
    bad = small_dirty_data()
    bad["result"] = "Pass"      # validate() needs this column
    results = dict(validate(bad))
    # the dirty data has duplicates, missing values and wrong ages
    assert results["No duplicate rows"] == False
    assert results["No missing values"] == False
    assert results["age between 15 and 40"] == False


def test_new_features_are_added():
    clean = clean_data(small_dirty_data())
    with_features = add_features(clean)
    for col in ["attendance_x_study", "study_per_sleep", "study_level"]:
        assert col in with_features.columns


def test_preprocessor_output_has_no_nan():
    clean = clean_data(small_dirty_data())
    features = add_features(clean)[NUMBER_COLUMNS + CATEGORY_COLUMNS]
    output = build_preprocessor().fit_transform(features)
    assert not np.isnan(np.asarray(output.todense() if hasattr(output, "todense") else output)).any()


def test_saved_model_predicts():
    import joblib
    from config import MODEL_DIR
    model_file = os.path.join(MODEL_DIR, "best_model.joblib")
    if not os.path.exists(model_file):
        return   # model not trained yet
    model = joblib.load(model_file)
    clean = clean_data(small_dirty_data())
    features = add_features(clean)[NUMBER_COLUMNS + CATEGORY_COLUMNS]
    answers = model.predict(features)
    assert set(answers) <= {"Pass", "Fail"}

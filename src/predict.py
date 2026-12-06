# predict.py
# Loads the exported model and predicts Pass/Fail for new students.
# Usage:   python predict.py
# (it predicts for 3 example students written below)

import os
import joblib
import pandas as pd
from config import MODEL_DIR
from preprocessing import add_features


def main():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))

    # three new students (final_marks is not needed)
    new_students = pd.DataFrame({
        "gender": ["Male", "Female", "Female"],
        "age": [19, 18, 20],
        "course": ["BCA", "BBA", "BSc"],
        "attendance_percent": [92, 55, 75],
        "study_hours_per_day": [4.5, 1.0, 3.0],
        "previous_marks": [78, 45, 60],
        "assignments_submitted": [9, 3, 6],
        "internet_access": ["Yes", "No", "Yes"],
        "part_time_job": ["No", "Yes", "No"],
        "sleep_hours": [7, 6, 7],
    })

    new_students = add_features(new_students)
    answers = model.predict(new_students)
    chance = model.predict_proba(new_students)

    # probability of "Pass" is the column of the class named Pass
    pass_column = list(model.classes_).index("Pass")
    for i in range(len(new_students)):
        print("Student", i + 1, "->", answers[i],
              "(chance of passing:", round(chance[i][pass_column] * 100, 1), "%)")


if __name__ == "__main__":
    main()

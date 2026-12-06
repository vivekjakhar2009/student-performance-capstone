# step1_acquire_data.py
# STEP 1: Data acquisition
#
# I could not get a real college database (it is private), so this script
# creates a SIMULATED survey of 600 students. I added some mistakes on
# purpose (missing values, duplicate rows, wrong entries) so that the
# cleaning and validation steps have real work to do.

import os
import numpy as np
import pandas as pd
from config import RAW_FILE, RANDOM_SEED, PASS_MARKS


def make_students(n=600):
    np.random.seed(RANDOM_SEED)

    student_id = np.arange(1001, 1001 + n)
    gender = np.random.choice(["Male", "Female"], n)
    age = np.random.randint(17, 24, n)
    course = np.random.choice(["BCA", "BBA", "BCom", "BSc"], n)
    attendance = np.random.normal(75, 12, n).clip(30, 100).round(1)
    study_hours = np.random.normal(3, 1.2, n).clip(0, 8).round(1)
    previous_marks = np.random.normal(60, 14, n).clip(10, 100).round(1)
    assignments = np.random.randint(0, 11, n)
    internet = np.random.choice(["Yes", "No"], n, p=[0.8, 0.2])
    job = np.random.choice(["Yes", "No"], n, p=[0.25, 0.75])
    sleep = np.random.normal(7, 1, n).clip(4, 10).round(1)

    # final marks depend on the other columns + some random noise
    final = (
        0.30 * previous_marks
        + 0.25 * attendance
        + 4.0 * study_hours
        + 1.5 * assignments
        - 5 * (job == "Yes")
        + 2 * (internet == "Yes")
        + np.random.normal(0, 6, n)
        - 12
    )
    final = final.clip(0, 100).round(1)

    df = pd.DataFrame({
        "student_id": student_id,
        "gender": gender,
        "age": age,
        "course": course,
        "attendance_percent": attendance,
        "study_hours_per_day": study_hours,
        "previous_marks": previous_marks,
        "assignments_submitted": assignments,
        "internet_access": internet,
        "part_time_job": job,
        "sleep_hours": sleep,
        "final_marks": final,
    })
    return df


def add_mistakes(df):
    """Put some dirty data in, like a real survey would have."""
    np.random.seed(RANDOM_SEED + 1)
    df = df.copy()
    n = len(df)

    # missing values in a few columns
    for col, count in [("attendance_percent", 25), ("study_hours_per_day", 20),
                       ("sleep_hours", 30), ("previous_marks", 15),
                       ("internet_access", 10)]:
        rows = np.random.choice(n, count, replace=False)
        df.loc[rows, col] = np.nan

    # same word written in different ways
    rows = np.random.choice(n, 40, replace=False)
    df.loc[rows, "gender"] = df.loc[rows, "gender"].str.upper()
    rows = np.random.choice(n, 30, replace=False)
    df.loc[rows, "course"] = df.loc[rows, "course"].str.lower()
    rows = np.random.choice(n, 20, replace=False)
    df.loc[rows, "part_time_job"] = df.loc[rows, "part_time_job"].str.lower()

    # impossible values (typing mistakes)
    df.loc[[5, 77, 310], "attendance_percent"] = [150, 120, 250]
    df.loc[[12, 410], "age"] = [-1, 99]
    df.loc[[200], "study_hours_per_day"] = 24

    # duplicate rows
    dup = df.sample(12, random_state=1)
    df = pd.concat([df, dup], ignore_index=True)

    return df


def main():
    df = make_students(600)
    df = add_mistakes(df)
    os.makedirs(os.path.dirname(RAW_FILE), exist_ok=True)
    df.to_csv(RAW_FILE, index=False)
    print("Raw data saved:", RAW_FILE)
    print("Rows:", len(df), " Columns:", df.shape[1])
    print("Pass mark used later:", PASS_MARKS)


if __name__ == "__main__":
    main()

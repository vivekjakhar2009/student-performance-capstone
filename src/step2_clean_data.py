# step2_clean_data.py
# STEP 2: Data cleaning
# Reads the raw csv, fixes the mistakes and saves a clean csv.

import pandas as pd
import numpy as np
from config import RAW_FILE, CLEAN_FILE, PASS_MARKS


def clean_data(df):
    """Takes the raw dataframe and returns the cleaned dataframe."""
    df = df.copy()

    # 1. remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print("Duplicates removed:", before - len(df))

    # 2. make text columns consistent
    df["gender"] = df["gender"].str.strip().str.title()
    df["course"] = df["course"].str.strip().str.upper()
    # BCom should stay as BCom
    df["course"] = df["course"].replace({"BCOM": "BCom", "BSC": "BSc"})
    df["part_time_job"] = df["part_time_job"].str.strip().str.title()
    df["internet_access"] = df["internet_access"].str.strip().str.title()

    # 3. wrong values -> make them missing (NaN) so that we can fill them
    df.loc[(df["age"] < 15) | (df["age"] > 40), "age"] = np.nan
    df.loc[(df["attendance_percent"] < 0) | (df["attendance_percent"] > 100),
           "attendance_percent"] = np.nan
    df.loc[df["study_hours_per_day"] > 16, "study_hours_per_day"] = np.nan

    # 4. fill missing values
    #    numbers -> median, text -> most common value (mode)
    number_cols = ["age", "attendance_percent", "study_hours_per_day",
                   "previous_marks", "sleep_hours"]
    for col in number_cols:
        df[col] = df[col].fillna(df[col].median())

    df["internet_access"] = df["internet_access"].fillna(
        df["internet_access"].mode()[0])

    # 5. age should be a whole number
    df["age"] = df["age"].round().astype(int)

    # 6. add the target column: Pass or Fail
    df["result"] = np.where(df["final_marks"] >= PASS_MARKS, "Pass", "Fail")

    return df.reset_index(drop=True)


def main():
    raw = pd.read_csv(RAW_FILE)
    print("Raw rows:", len(raw))
    clean = clean_data(raw)
    clean.to_csv(CLEAN_FILE, index=False)
    print("Clean rows:", len(clean))
    print("Saved:", CLEAN_FILE)


if __name__ == "__main__":
    main()

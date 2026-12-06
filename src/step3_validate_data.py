# step3_validate_data.py
# STEP 3: Data validation
# Checks the clean data against some rules and writes a small report.
# If any rule fails the script says FAILED.

import pandas as pd
from config import CLEAN_FILE, VALIDATION_REPORT


def validate(df):
    """Returns a list of (rule name, passed True/False)."""
    results = []

    results.append(("No missing values", df.isnull().sum().sum() == 0))
    results.append(("No duplicate rows", df.duplicated().sum() == 0))
    results.append(("student_id is unique", df["student_id"].is_unique))
    results.append(("age between 15 and 40",
                    df["age"].between(15, 40).all()))
    results.append(("attendance between 0 and 100",
                    df["attendance_percent"].between(0, 100).all()))
    results.append(("study hours between 0 and 16",
                    df["study_hours_per_day"].between(0, 16).all()))
    results.append(("sleep hours between 0 and 24",
                    df["sleep_hours"].between(0, 24).all()))
    results.append(("marks between 0 and 100",
                    df["final_marks"].between(0, 100).all() and
                    df["previous_marks"].between(0, 100).all()))
    results.append(("assignments between 0 and 10",
                    df["assignments_submitted"].between(0, 10).all()))
    results.append(("gender is Male/Female",
                    df["gender"].isin(["Male", "Female"]).all()))
    results.append(("course is BCA/BBA/BCom/BSc",
                    df["course"].isin(["BCA", "BBA", "BCom", "BSc"]).all()))
    results.append(("Yes/No columns are valid",
                    df["internet_access"].isin(["Yes", "No"]).all() and
                    df["part_time_job"].isin(["Yes", "No"]).all()))
    results.append(("result is Pass/Fail",
                    df["result"].isin(["Pass", "Fail"]).all()))
    return results


def main():
    df = pd.read_csv(CLEAN_FILE)
    results = validate(df)

    lines = ["VALIDATION REPORT", "Rows checked: " + str(len(df)), ""]
    failed = 0
    for name, ok in results:
        status = "PASSED" if ok else "FAILED"
        if not ok:
            failed += 1
        lines.append(status + "  -  " + name)
    lines.append("")
    lines.append("Total rules: " + str(len(results)) + ", failed: " + str(failed))

    text = "\n".join(lines)
    print(text)
    with open(VALIDATION_REPORT, "w") as f:
        f.write(text + "\n")

    if failed > 0:
        raise SystemExit("Validation failed!")


if __name__ == "__main__":
    main()

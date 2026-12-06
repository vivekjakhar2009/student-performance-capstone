# config.py
# All the file paths and common settings are kept here
# so that I don't have to repeat them in every script.

import os

# base folder of the project (one level above src)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FILE = os.path.join(BASE_DIR, "data", "raw", "students_raw.csv")
CLEAN_FILE = os.path.join(BASE_DIR, "data", "processed", "students_clean.csv")
ML_FILE = os.path.join(BASE_DIR, "data", "processed", "students_ml_ready.csv")
SAMPLE_FILE = os.path.join(BASE_DIR, "sample_data", "students_sample.csv")
VALIDATION_REPORT = os.path.join(BASE_DIR, "outputs", "validation_report.txt")
CHART_DIR = os.path.join(BASE_DIR, "outputs", "charts")
DASHBOARD_FILE = os.path.join(BASE_DIR, "outputs", "dashboard.html")
MODEL_DIR = os.path.join(BASE_DIR, "models")
EXPERIMENT_LOG = os.path.join(BASE_DIR, "experiments", "experiment_log.csv")

# pass mark for the final exam
PASS_MARKS = 40

# fixed seed so that results are same every time
RANDOM_SEED = 42

# column groups (used by the preprocessing pipeline)
NUMBER_COLUMNS = [
    "age", "attendance_percent", "study_hours_per_day", "previous_marks",
    "assignments_submitted", "sleep_hours", "attendance_x_study",
    "study_per_sleep",
]
CATEGORY_COLUMNS = [
    "gender", "course", "internet_access", "part_time_job", "study_level",
]
TARGET = "result"

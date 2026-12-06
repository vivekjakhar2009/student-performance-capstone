# preprocessing.py
# Reusable preprocessing code. Both the training script and the
# notebook import these functions, so the same steps are used everywhere.

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import NUMBER_COLUMNS, CATEGORY_COLUMNS


def add_features(df):
    """Feature engineering: makes new columns from the old ones."""
    df = df.copy()

    # attendance and study together (a student who does both should do well)
    df["attendance_x_study"] = df["attendance_percent"] * df["study_hours_per_day"]

    # study hours compared to sleep hours
    df["study_per_sleep"] = (df["study_hours_per_day"] / df["sleep_hours"]).round(3)

    # group study hours into Low / Medium / High
    df["study_level"] = pd.cut(
        df["study_hours_per_day"],
        bins=[-1, 2, 4, 100],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    return df


def build_preprocessor():
    """Returns a ColumnTransformer that
       - fills missing numbers with median and scales them
       - fills missing text with most common value and one-hot encodes it
    """
    number_steps = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    category_steps = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numbers", number_steps, NUMBER_COLUMNS),
        ("categories", category_steps, CATEGORY_COLUMNS),
    ])
    return preprocessor

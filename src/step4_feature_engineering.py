# step4_feature_engineering.py
# STEP 4: Feature engineering
# Adds new columns and saves two ML-ready files:
#   students_ml_ready.csv   -> features + result (readable, not scaled)
#   students_ml_encoded.csv -> fully numeric (scaled + one-hot encoded)

import pandas as pd
from config import CLEAN_FILE, ML_FILE, SAMPLE_FILE, NUMBER_COLUMNS, \
    CATEGORY_COLUMNS, TARGET
from preprocessing import add_features, build_preprocessor


def main():
    df = pd.read_csv(CLEAN_FILE)
    df = add_features(df)

    # keep only the columns the model is allowed to see.
    # final_marks is NOT kept, because result is made from it
    # (keeping it would be cheating / data leakage).
    columns = NUMBER_COLUMNS + CATEGORY_COLUMNS + [TARGET]
    ml = df[columns]
    ml.to_csv(ML_FILE, index=False)
    print("Saved:", ML_FILE, ml.shape)

    # numeric version (for people who want to use the data directly)
    pre = build_preprocessor()
    array = pre.fit_transform(ml.drop(columns=[TARGET]))
    names = pre.get_feature_names_out()
    encoded = pd.DataFrame(array, columns=names)
    encoded[TARGET] = ml[TARGET].values
    encoded_file = ML_FILE.replace("ml_ready", "ml_encoded")
    encoded.round(4).to_csv(encoded_file, index=False)
    print("Saved:", encoded_file, encoded.shape)

    # small sample file for the GitHub repo
    df.sample(50, random_state=42).to_csv(SAMPLE_FILE, index=False)
    print("Saved sample:", SAMPLE_FILE)


if __name__ == "__main__":
    main()

# step6_train_models.py
# STEP 6: Train models + experiment tracking
# Trains a few models, writes every run into experiments/experiment_log.csv
# and saves the best model (full pipeline) in the models folder.

import os
import datetime
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)
from config import ML_FILE, MODEL_DIR, EXPERIMENT_LOG, CHART_DIR, TARGET, \
    RANDOM_SEED
from preprocessing import build_preprocessor


def main():
    df = pd.read_csv(ML_FILE)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # 80% training, 20% testing. stratify keeps the Pass/Fail ratio same
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)
    print("Train rows:", len(X_train), " Test rows:", len(X_test))

    # the experiments I want to try
    experiments = [
        ("Logistic Regression", "C=1.0",
         LogisticRegression(C=1.0, max_iter=1000)),
        ("Logistic Regression", "C=0.1",
         LogisticRegression(C=0.1, max_iter=1000)),
        ("Decision Tree", "max_depth=3",
         DecisionTreeClassifier(max_depth=3, random_state=RANDOM_SEED)),
        ("Decision Tree", "max_depth=6",
         DecisionTreeClassifier(max_depth=6, random_state=RANDOM_SEED)),
        ("Random Forest", "n_estimators=100, max_depth=5",
         RandomForestClassifier(n_estimators=100, max_depth=5,
                                random_state=RANDOM_SEED)),
        ("Random Forest", "n_estimators=200, max_depth=8",
         RandomForestClassifier(n_estimators=200, max_depth=8,
                                random_state=RANDOM_SEED)),
    ]

    log_rows = []
    best_f1 = -1
    best_pipeline = None
    best_name = ""

    for number, (name, params, model) in enumerate(experiments, start=1):
        # preprocessing + model in one pipeline
        pipe = Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        # "Pass" is the positive class
        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred, pos_label="Pass")
        rec = recall_score(y_test, pred, pos_label="Pass")
        f1 = f1_score(y_test, pred, pos_label="Pass")

        print(number, name, "|", params, "| accuracy:", round(acc, 3),
              "| f1:", round(f1, 3))

        log_rows.append({
            "run_id": number,
            "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": name,
            "parameters": params,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
        })

        if f1 > best_f1:
            best_f1 = f1
            best_pipeline = pipe
            best_name = name + " (" + params + ")"

    # save the experiment log
    os.makedirs(os.path.dirname(EXPERIMENT_LOG), exist_ok=True)
    log = pd.DataFrame(log_rows)
    log.to_csv(EXPERIMENT_LOG, index=False)
    print("\nExperiment log saved:", EXPERIMENT_LOG)

    # save the best model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_file = os.path.join(MODEL_DIR, "best_model.joblib")
    joblib.dump(best_pipeline, model_file)
    print("Best model:", best_name, "| f1 =", round(best_f1, 3))
    print("Model saved:", model_file)

    # confusion matrix of the best model
    pred = best_pipeline.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=["Pass", "Fail"])
    ConfusionMatrixDisplay(cm, display_labels=["Pass", "Fail"]).plot(
        cmap="Blues")
    plt.title("Confusion matrix - best model")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "09_confusion_matrix.png"), dpi=110)
    plt.close()

    # model comparison chart
    plt.figure(figsize=(8, 4))
    labels = [str(r["run_id"]) + ". " + r["model"] for r in log_rows]
    plt.barh(labels, log["f1_score"], color="#4a78b5")
    plt.xlim(0, 1)
    plt.xlabel("F1 score")
    plt.title("Model comparison (all experiments)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "10_model_comparison.png"), dpi=110)
    plt.close()

    # feature importance
    # Random Forest / Decision Tree have feature_importances_
    # Logistic Regression has coef_ (positive number = more chance to Pass)
    model = best_pipeline.named_steps["model"]
    names = best_pipeline.named_steps["preprocess"].get_feature_names_out()
    names = [n.split("__")[1] for n in names]
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=names)
        title = "Top 10 important features"
        xlabel = "Importance"
    else:
        imp = pd.Series(model.coef_[0], index=names)
        title = "Top 10 features (Logistic Regression coefficients)"
        xlabel = "Coefficient (positive = helps Pass)"
    imp = imp.reindex(imp.abs().sort_values().tail(10).index)
    plt.figure(figsize=(7, 4.5))
    colors = ["#4c9f70" if v >= 0 else "#d9534f" for v in imp.values]
    imp.plot(kind="barh", color=colors)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "11_feature_importance.png"), dpi=110)
    plt.close()
    print("Top features:", list(imp.index[::-1][:3]))

    # also save the test-set results for the report
    test_result = X_test.copy()
    test_result["actual"] = y_test.values
    test_result["predicted"] = pred
    test_result.to_csv(os.path.join(os.path.dirname(EXPERIMENT_LOG),
                                    "test_predictions.csv"), index=False)


if __name__ == "__main__":
    main()

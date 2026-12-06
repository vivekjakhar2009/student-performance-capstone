# step5_eda_charts.py
# STEP 5: EDA (Exploratory Data Analysis) and visualization
# Makes the charts and saves them as png files in outputs/charts

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # so that it works without a screen
import matplotlib.pyplot as plt
import seaborn as sns
from config import CLEAN_FILE, CHART_DIR


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, name), dpi=110)
    plt.close()
    print("Saved chart:", name)


def main():
    os.makedirs(CHART_DIR, exist_ok=True)
    df = pd.read_csv(CLEAN_FILE)
    sns.set_style("whitegrid")

    # 1. pass / fail count
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x="result", order=["Pass", "Fail"],
                  hue="result", palette=["#4c9f70", "#d9534f"], legend=False)
    plt.title("Pass vs Fail students")
    plt.xlabel("Result")
    plt.ylabel("Number of students")
    save("01_pass_fail_count.png")

    # 2. final marks distribution
    plt.figure(figsize=(6, 4))
    sns.histplot(df["final_marks"], bins=25, color="#4a78b5")
    plt.axvline(40, color="red", linestyle="--", label="Pass mark (40)")
    plt.title("Distribution of final marks")
    plt.xlabel("Final marks")
    plt.legend()
    save("02_marks_distribution.png")

    # 3. attendance vs final marks
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="attendance_percent", y="final_marks",
                    hue="result", palette={"Pass": "#4c9f70", "Fail": "#d9534f"},
                    alpha=0.7)
    plt.title("Attendance vs final marks")
    plt.xlabel("Attendance (%)")
    plt.ylabel("Final marks")
    save("03_attendance_vs_marks.png")

    # 4. study hours vs final marks
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="study_hours_per_day", y="final_marks",
                    hue="result", palette={"Pass": "#4c9f70", "Fail": "#d9534f"},
                    alpha=0.7)
    plt.title("Study hours per day vs final marks")
    plt.xlabel("Study hours per day")
    plt.ylabel("Final marks")
    save("04_study_vs_marks.png")

    # 5. average marks by course
    plt.figure(figsize=(6, 4))
    avg = df.groupby("course")["final_marks"].mean().sort_values()
    sns.barplot(x=avg.index, y=avg.values, hue=avg.index, palette="Blues",
                legend=False)
    plt.title("Average final marks by course")
    plt.xlabel("Course")
    plt.ylabel("Average marks")
    save("05_marks_by_course.png")

    # 6. pass percentage by part-time job
    plt.figure(figsize=(5, 4))
    rate = df.groupby("part_time_job")["result"].apply(
        lambda x: (x == "Pass").mean() * 100)
    sns.barplot(x=rate.index, y=rate.values, hue=rate.index,
                palette=["#4a78b5", "#e0a030"], legend=False)
    plt.title("Pass % by part-time job")
    plt.xlabel("Has part-time job")
    plt.ylabel("Pass %")
    plt.ylim(0, 100)
    save("06_job_vs_pass.png")

    # 7. boxplot: marks by study level
    plt.figure(figsize=(6, 4))
    temp = df.copy()
    temp["study_level"] = pd.cut(temp["study_hours_per_day"],
                                 bins=[-1, 2, 4, 100],
                                 labels=["Low", "Medium", "High"])
    sns.boxplot(data=temp, x="study_level", y="final_marks",
                hue="study_level", palette="Set2", legend=False)
    plt.title("Final marks by study level")
    plt.xlabel("Study level")
    plt.ylabel("Final marks")
    save("07_marks_by_study_level.png")

    # 8. correlation heatmap
    plt.figure(figsize=(7, 5.5))
    numbers = df[["age", "attendance_percent", "study_hours_per_day",
                  "previous_marks", "assignments_submitted", "sleep_hours",
                  "final_marks"]]
    sns.heatmap(numbers.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1)
    plt.title("Correlation heatmap")
    save("08_correlation_heatmap.png")

    # print a few facts used in the report
    print()
    print("Pass percentage:", round((df["result"] == "Pass").mean() * 100, 1))
    print("Correlations with final_marks:")
    print(numbers.corr()["final_marks"].drop("final_marks").round(2))


if __name__ == "__main__":
    main()

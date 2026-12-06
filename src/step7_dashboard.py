# step7_dashboard.py
# STEP 7: Dashboard
# Makes a single HTML page (outputs/dashboard.html) with the main numbers,
# charts and the experiment table. Open it in any browser.

import os
import base64
import pandas as pd
from config import CLEAN_FILE, EXPERIMENT_LOG, CHART_DIR, DASHBOARD_FILE


def image_tag(file_name, title):
    """Reads a png and puts it inside the html (so it is a single file)."""
    path = os.path.join(CHART_DIR, file_name)
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return ('<div class="card"><h3>' + title + '</h3>'
            '<img src="data:image/png;base64,' + data + '"></div>')


def main():
    df = pd.read_csv(CLEAN_FILE)
    log = pd.read_csv(EXPERIMENT_LOG)

    total = len(df)
    pass_percent = round((df["result"] == "Pass").mean() * 100, 1)
    avg_marks = round(df["final_marks"].mean(), 1)
    avg_attendance = round(df["attendance_percent"].mean(), 1)
    best = log.sort_values("f1_score", ascending=False).iloc[0]

    html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Student Performance Dashboard</title>
<style>
  body { font-family: Arial, sans-serif; background: #f2f4f8; margin: 0; }
  h1 { background: #2c3e73; color: white; margin: 0; padding: 18px 25px; }
  .kpis { display: flex; gap: 15px; padding: 20px 25px 5px 25px; flex-wrap: wrap; }
  .kpi { background: white; padding: 15px 25px; border-radius: 8px;
         box-shadow: 0 1px 4px #bbb; min-width: 150px; }
  .kpi .num { font-size: 28px; font-weight: bold; color: #2c3e73; }
  .kpi .label { color: #666; font-size: 13px; }
  .grid { display: flex; flex-wrap: wrap; gap: 15px; padding: 15px 25px; }
  .card { background: white; padding: 12px; border-radius: 8px;
          box-shadow: 0 1px 4px #bbb; }
  .card h3 { margin: 0 0 8px 0; font-size: 15px; color: #333; }
  .card img { width: 430px; max-width: 100%; }
  table { border-collapse: collapse; background: white; margin: 0 25px 25px 25px; }
  th, td { border: 1px solid #ccc; padding: 6px 12px; font-size: 13px; }
  th { background: #e4e8f2; }
  h2 { margin: 15px 25px 5px 25px; color: #2c3e73; font-size: 18px; }
</style>
</head>
<body>
<h1>Student Performance Dashboard</h1>
<div class="kpis">
"""
    kpis = [
        (str(total), "Students"),
        (str(pass_percent) + "%", "Pass percentage"),
        (str(avg_marks), "Average final marks"),
        (str(avg_attendance) + "%", "Average attendance"),
        (str(best["model"]), "Best model"),
        (str(round(best["accuracy"] * 100, 1)) + "%", "Best model accuracy"),
    ]
    for number, label in kpis:
        html += ('<div class="kpi"><div class="num">' + number + '</div>'
                 '<div class="label">' + label + '</div></div>\n')
    html += "</div>\n<h2>Data exploration</h2>\n<div class='grid'>\n"

    charts = [
        ("01_pass_fail_count.png", "Pass vs Fail"),
        ("02_marks_distribution.png", "Marks distribution"),
        ("03_attendance_vs_marks.png", "Attendance vs marks"),
        ("04_study_vs_marks.png", "Study hours vs marks"),
        ("05_marks_by_course.png", "Average marks by course"),
        ("06_job_vs_pass.png", "Part-time job vs pass %"),
        ("07_marks_by_study_level.png", "Marks by study level"),
        ("08_correlation_heatmap.png", "Correlation heatmap"),
    ]
    for file_name, title in charts:
        html += image_tag(file_name, title) + "\n"
    html += "</div>\n<h2>Model results</h2>\n<div class='grid'>\n"

    for file_name, title in [("10_model_comparison.png", "Model comparison"),
                             ("09_confusion_matrix.png", "Confusion matrix"),
                             ("11_feature_importance.png", "Top features")]:
        html += image_tag(file_name, title) + "\n"
    html += "</div>\n<h2>Experiment log</h2>\n"
    html += log.drop(columns=["time"]).to_html(index=False, border=0)
    html += "\n</body>\n</html>\n"

    with open(DASHBOARD_FILE, "w", encoding="utf-8") as f:
        f.write(html)
    print("Dashboard saved:", DASHBOARD_FILE)


if __name__ == "__main__":
    main()

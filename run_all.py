# run_all.py
# Runs the whole project from start to end with one command:
#     python run_all.py

import subprocess
import sys
import os

steps = [
    "step1_acquire_data.py",
    "step2_clean_data.py",
    "step3_validate_data.py",
    "step4_feature_engineering.py",
    "step5_eda_charts.py",
    "step6_train_models.py",
    "step7_dashboard.py",
    "predict.py",
]

src_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")

for step in steps:
    print("\n========== Running", step, "==========")
    result = subprocess.run([sys.executable, step], cwd=src_folder)
    if result.returncode != 0:
        print("Stopped:", step, "failed")
        sys.exit(1)

print("\nAll steps finished. Open outputs/dashboard.html in your browser.")

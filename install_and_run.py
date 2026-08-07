"""
install_and_run.py
Script that installs dependencies and runs the full pipeline.
Using subprocess so pip completes before we proceed.
"""
import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PIP = os.path.join(ROOT, ".venv", "Scripts", "pip.exe")

def run(cmd, check=True, **kwargs):
    print(f"\n{'='*60}")
    print(f"RUNNING: {' '.join(cmd)}")
    print('='*60)
    result = subprocess.run(cmd, **kwargs)
    if check and result.returncode != 0:
        print(f"ERROR: Command failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    return result

# Step 1: Install
print("\n>>> STEP 1: Installing dependencies...")
run([PIP, "install", "-r", "requirements.txt"])

# Step 2: Verify
print("\n>>> STEP 2: Verifying core imports...")
run([PYTHON, "-c", 
     "import pandas, numpy, xgboost, lifetimes, fastapi, mlflow, sklearn, joblib; "
     "print('OK - pandas', pandas.__version__, 'xgb', xgboost.__version__)"])

# Step 3: Preprocess
print("\n>>> STEP 3: Running preprocessing...")
run([PYTHON, "-m", "src.data.preprocess"])

# Step 4: Train churn
print("\n>>> STEP 4: Training churn model...")
run([PYTHON, "-m", "src.models.train_churn"])

# Step 5: Train LTV
print("\n>>> STEP 5: Training LTV model...")
run([PYTHON, "-m", "src.models.train_ltv"])

# Step 6: Run tests
print("\n>>> STEP 6: Running pytest...")
result = run([PYTHON, "-m", "pytest", "tests/", "-v", "--tb=short"], check=False)
pytest_exit = result.returncode

print(f"\n>>> ALL PIPELINE STAGES COMPLETE. pytest exit code: {pytest_exit}")

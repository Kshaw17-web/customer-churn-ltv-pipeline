"""
scripts/full_pipeline.py
========================
Complete pipeline execution script: installs deps, trains models,
evaluates metrics, benchmarks API, and generates PROJECT_METRICS.md.
Run from project root: python scripts/full_pipeline.py
"""
import os
import sys
import subprocess
import time
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if (ROOT / ".venv_app" / "Scripts" / "python.exe").exists():
    VENV_PY = ROOT / ".venv_app" / "Scripts" / "python.exe"
    VENV_PIP = ROOT / ".venv_app" / "Scripts" / "pip.exe"
elif (ROOT / ".venv" / "Scripts" / "python.exe").exists():
    VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
    VENV_PIP = ROOT / ".venv" / "Scripts" / "pip.exe"
else:
    VENV_PY = Path(sys.executable)
    VENV_PIP = Path(sys.executable).parent / "pip.exe"

os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

def run(cmd, cwd=None, timeout=600, check=True, capture=False):
    print(f"\n>>> {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd or ROOT),
        capture_output=capture,
        text=True,
        timeout=timeout,
    )
    if check and result.returncode != 0:
        print("STDERR:", result.stderr[:2000] if capture else "")
        raise RuntimeError(f"Command failed: {result.returncode}")
    return result

# ── 1. INSTALL ────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 1: Checking dependencies...")
print("="*70)
try:
    import pandas, numpy, xgboost, lifetimes, fastapi, sklearn, joblib, pydantic, uvicorn, pytest, httpx
    print("[OK] Dependencies already installed.")
except ImportError:
    run([VENV_PIP, "install", "-r", "requirements.txt"], timeout=1200)
    print("[OK] All dependencies installed.")

# ── 2. PREPROCESS ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 2: Preprocessing data...")
print("="*70)
run([VENV_PY, "-m", "src.data.preprocess"])
print("[OK] Preprocessing complete.")

# ── 3. TRAIN CHURN ────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 3: Training XGBoost churn model...")
print("="*70)
run([VENV_PY, "-m", "src.models.train_churn"])
print("[OK] Churn model trained.")

# ── 4. TRAIN LTV ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 4: Training BG/NBD + Gamma-Gamma LTV model...")
print("="*70)
run([VENV_PY, "-m", "src.models.train_ltv"])
print("[OK] LTV model trained.")

# ── 5. EVALUATE & BENCHMARK ───────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 5: Running evaluation, benchmarking, and pytest...")
print("="*70)
run([VENV_PY, "scripts/evaluate_and_report.py"])

print("\n✓✓✓ ALL STEPS COMPLETE. Check PROJECT_METRICS.md ✓✓✓")

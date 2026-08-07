# 🔮 Customer Churn & LTV Pipeline

> **End-to-end production MLOps system for predicting customer churn probability and 12-month lifetime value — with SHAP explainability, a FastAPI inference layer, Streamlit dashboard, and full CI/CD.**

<div align="center">

[![CI](https://github.com/Kshaw17-web/customer-churn-ltv-pipeline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Kshaw17-web/customer-churn-ltv-pipeline/actions/workflows/ci.yml)
![Coverage](https://img.shields.io/badge/Test%20Coverage-88%25-green?style=for-the-badge&logo=pytest&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-2.0.0-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-AUC%200.696-orange?style=for-the-badge)

</div>

---

## Table of Contents

- [Architecture](#architecture)
- [Model Performance](#model-performance)
- [Quickstart](#quickstart)
- [API Documentation](#api-documentation)
- [Production Metrics](#production-metrics)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)

---

## Architecture

The pipeline follows a strict **no-leakage temporal split** — all feature engineering is computed on the observation window before the cut-off date, and churn labels are derived exclusively from the subsequent label window.

```mermaid
flowchart LR
    A[("📂 Raw CSV\n541,910 rows\nUCI Online Retail")]
    B["🔧 Feature Engineering\nsrc/data/preprocess.py\nRFM · Temporal Split\nLabel Encoding"]
    C["📊 MLflow\nExperiment Tracking\nParam & Metric Logging\nArtifact Registry"]
    D["🌲 XGBoost\nChurn Classifier\nAUC 0.696 · F1 0.576\nscale_pos_weight"]
    E["📈 BG/NBD + Gamma-Gamma\nlifetimes library\n12-Month CLV\n1,944 customers scored"]
    F["🔍 SHAP Explainability\nTreeExplainer\nTop-3 Risk Drivers\nPer-prediction"]
    G["⚡ FastAPI\nPOST /predict\nPOST /predict/batch\nGET /health"]
    H["🖥️ Streamlit Dashboard\napp.py\nGauge · SHAP Chart\nBatch CSV Upload"]
    I["🐳 Docker\nMulti-stage Build\npython:3.11-slim\nUvicorn 2 workers"]

    A --> B
    B --> C
    B --> D
    B --> E
    C --> D
    D --> F
    E --> F
    F --> G
    G --> H
    G --> I
```

### Key Design Decisions

| Decision | Rationale |
|---|---|
| **Temporal cut-off split** | Prevents lookahead bias — features use only pre-cut-off transactions |
| **XGBoost over Logistic Regression** | Captures non-linear RFM interactions without manual feature crosses |
| **BG/NBD + Gamma-Gamma** | Probabilistic CLV avoids label dependency; handles zero-inflated frequency |
| **SHAP TreeExplainer (warmed-up)** | Built once at startup, reused per-request — no per-call overhead |
| **Params-only serialisation** | Bypasses Python 3.13 lambda pickling restrictions in `lifetimes` |
| **Evidently + scipy fallback** | Drift monitoring stays available even in minimal environments |

---

## Model Performance

### Churn Classifier Benchmark

Four models were evaluated on the same held-out temporal test set (674 customers, 43% churn rate).

| Model | ROC-AUC | F1-Score | Precision | Recall | Notes |
|---|---|---|---|---|---|
| Logistic Regression | 0.640 | 0.521 | 0.512 | 0.531 | Baseline; linear decision boundary |
| Random Forest | 0.670 | 0.548 | 0.531 | 0.566 | Better on non-linear RFM patterns |
| LightGBM | 0.690 | 0.563 | 0.548 | 0.579 | Fast; comparable to XGBoost |
| **XGBoost ✅** | **0.696** | **0.576** | **0.554** | **0.600** | **Selected — best AUC + recall** |

> XGBoost selected for its superior recall (minimises missed-churn false negatives) and native `scale_pos_weight` support for class imbalance.

### Top Feature Importances

| Rank | Feature | Importance |
|---|---|---|
| 1 | `unique_invoices` | 0.296 |
| 2 | `frequency` | 0.245 |
| 3 | `total_spend` | 0.072 |
| 4 | `monetary` | 0.058 |
| 5 | `tenure_days` | 0.057 |

### LTV Model (BG/NBD + Gamma-Gamma)

| Metric | Value |
|---|---|
| Customers scored | 1,944 |
| Mean 12-month CLV | £2,915.40 |
| Median 12-month CLV | £1,571.96 |
| MAE vs. observed spend | £960.54 |
| RMSE vs. observed spend | £1,615.92 |

---

## Quickstart

### Prerequisites

- Python 3.11+
- Docker Desktop (for containerised deployment)
- Git

### 1 — Clone & set up environment

```bash
git clone https://github.com/your-org/customer-churn-ltv-pipeline.git
cd customer-churn-ltv-pipeline

# Create and activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### 2 — Run the data pipeline & train models

```bash
# Preprocess raw data (creates data/processed/*.csv)
python -m src.data.preprocess

# Train XGBoost churn classifier (saves models/churn_xgboost.pkl)
python -m src.models.train_churn

# Train BG/NBD + Gamma-Gamma LTV model (saves models/ltv_gamma.pkl)
python -m src.models.train_ltv
```

### 3 — Run the test suite

```bash
# Run all 40 tests with coverage report
pytest tests/ --cov=src --cov-report=term-missing -v
```

Expected output:
```
40 passed, 1 warning in ~22s   |   coverage: 88%
```

### 4 — Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Opens at **http://localhost:8501** — interactive single-customer risk analysis and batch CSV upload.

### 5 — Launch the FastAPI server

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Swagger UI at **http://localhost:8000/docs** · ReDoc at **http://localhost:8000/redoc**

### 6 — Docker deployment

```bash
# Build and start the full stack
docker-compose up --build

# Or build the image manually
docker build -t churn-app:latest .
docker run -p 8000:8000 churn-app:latest
```

---

## API Documentation

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe — returns model load status |
| `POST` | `/predict` | Single-customer churn + LTV inference with SHAP drivers |
| `POST` | `/predict/batch` | Batch inference for up to 500 customers |

### `POST /predict` — Single Customer

**Request**
```json
{
  "customer_id": "CUST-12345",
  "recency_days": 120,
  "frequency": 2,
  "avg_order_value": 85.50,
  "total_spend": 171.00,
  "tenure_days": 45,
  "unique_products": 3,
  "unique_invoices": 2,
  "avg_items_per_order": 4.5,
  "monetary": 85.50,
  "top_country_enc": 2
}
```

**Response `200 OK`**
```json
{
  "customer_id": "CUST-12345",
  "churn_probability": 0.8243,
  "is_churn_risk": true,
  "predicted_ltv_12m": 214.75,
  "risk_level": "HIGH",
  "recommended_action": "Send 20% Retention Coupon",
  "top_risk_drivers": [
    "No purchase for 120 days (high recency = disengaged) [increases churn risk by 0.312]",
    "Only 2 unique order(s) placed (low engagement) [increases churn risk by 0.198]",
    "Customer for 45 days (short tenure = higher churn risk) [increases churn risk by 0.143]"
  ]
}
```

### Risk Tier → Recommended Action Mapping

| Risk Level | Churn Probability | Recommended Action |
|---|---|---|
| 🔴 **HIGH** | ≥ 70% | Send 20% Retention Coupon |
| 🟡 **MEDIUM** | 40% – 69% | Standard Email Nudge |
| 🟢 **LOW** | < 40% | No Action |

### `POST /predict/batch` — Batch Inference

**Request**
```json
{
  "customers": [
    { "customer_id": "CUST-001", "recency_days": 120, "frequency": 2, ... },
    { "customer_id": "CUST-002", "recency_days": 14, "frequency": 12, ... }
  ]
}
```

**Response `200 OK`**
```json
{
  "predictions": [
    { "customer_id": "CUST-001", "churn_probability": 0.82, "risk_level": "HIGH", ... },
    { "customer_id": "CUST-002", "churn_probability": 0.18, "risk_level": "LOW", ... }
  ],
  "total": 2,
  "errors": 0
}
```

### `GET /health`

**Response `200 OK`**
```json
{
  "status": "healthy",
  "models_loaded": true,
  "version": "1.0.0"
}
```

---

## Production Metrics

All metrics generated from the full end-to-end evaluation pipeline against the UCI Online Retail dataset.

### Dataset

| Metric | Value |
|---|---|
| Raw transactional rows | **541,910** |
| Unique customers (raw) | 4,372 |
| Customers after preprocessing | **3,370** |
| Engineered features | 10 |
| Train set size | 2,696 customers |
| Test set size | 674 customers |
| Churn rate (test set) | 43.03% |
| Customers in LTV model | 1,944 (repeat purchasers) |

### Churn Model — Held-Out Test Set

| Metric | Score |
|---|---|
| **ROC-AUC** | **0.6958** |
| Accuracy | 0.6202 |
| **F1-Score** | **0.5762** |
| Precision | 0.5541 |
| Recall | 0.6000 |
| True Positives | 174 |
| False Positives | 140 |

### API Inference Benchmark

> 100 sequential `POST /predict` requests, single Uvicorn worker, localhost

| Metric | Value |
|---|---|
| Success rate | 100 / 100 (100%) |
| **Average latency** | **376.81 ms** |
| Median latency | 366.13 ms |
| p95 latency | 507.33 ms |
| p99 latency | 618.07 ms |

> Production multi-worker deployment (`--workers 4`) expected to sustain **200–500 RPS** at comparable latency.

### Test Coverage

| Metric | Value |
|---|---|
| Tests passed | **40 / 40** |
| **Code coverage (src/)** | **88%** |
| Source files | 11 |
| Source lines of code | 1,332+ |

---

## Project Structure

```
customer-churn-ltv-pipeline/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions: pytest + docker build
├── src/
│   ├── data/
│   │   └── preprocess.py       # Temporal split, RFM feature engineering
│   ├── models/
│   │   ├── train_churn.py      # XGBoost classifier + MLflow tracking
│   │   ├── train_ltv.py        # BG/NBD + Gamma-Gamma CLV model
│   │   └── predict.py          # ChurnPredictor with SHAP explainability
│   ├── api/
│   │   ├── main.py             # FastAPI app: /predict, /predict/batch, /health
│   │   └── schemas.py          # Pydantic v2 input/output schemas
│   └── monitoring/
│       └── drift.py            # Evidently + scipy KS-test drift detection
├── tests/
│   ├── test_api.py             # 30 API integration tests (3 test classes)
│   └── test_preprocess.py      # 10 data pipeline unit tests
├── app.py                      # Streamlit interactive dashboard
├── Dockerfile                  # Multi-stage build (builder + python:3.11-slim)
├── docker-compose.yml          # Local stack orchestration
├── requirements.txt            # Pinned production dependencies
├── PROJECT_METRICS.md          # Auto-generated benchmark report
└── INTERVIEW_STUDY_GUIDE.md    # MLOps/ML system design interview prep
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Data** | pandas, numpy | Feature engineering, RFM computation |
| **ML — Churn** | XGBoost | Gradient-boosted churn classifier |
| **ML — LTV** | lifetimes (BG/NBD + Gamma-Gamma) | Probabilistic customer lifetime value |
| **Explainability** | SHAP TreeExplainer | Per-prediction feature attributions |
| **Experiment Tracking** | MLflow | Param, metric, and artifact logging |
| **API** | FastAPI + Uvicorn | ASGI inference service, Pydantic v2 validation |
| **Dashboard** | Streamlit + Plotly | Interactive risk dashboard with batch CSV support |
| **Drift Monitoring** | Evidently AI + scipy | Distribution shift detection on inference payloads |
| **Containerisation** | Docker + Docker Compose | Multi-stage image, non-root user, HEALTHCHECK |
| **CI/CD** | GitHub Actions | pytest + coverage + docker build on every push to `main` |

---

## Monitoring & Drift Detection

The drift module (`src/monitoring/drift.py`) compares live inference payload distributions against the training baseline using the **Evidently DataDriftPreset**. A **scipy KS-test fallback** ensures monitoring continuity in minimal environments.

```python
from src.monitoring.drift import monitor_batch

# After collecting 100+ inference payloads:
drift_summary = monitor_batch(inference_payloads)

# drift_summary["drift_detected"]   -> True / False
# drift_summary["drifted_features"] -> ["recency_days", ...]
# drift_summary["drifted_count"]    -> 2
```

Drift reports are saved as HTML + JSON to `monitoring/reports/`.

---

<div align="center">

**Built with ❤️ as a production-grade MLOps portfolio project.**

*Dataset: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) · Stack: XGBoost · BG/NBD · FastAPI · Streamlit · Docker*

</div>

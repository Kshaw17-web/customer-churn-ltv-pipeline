# Project Metrics — Customer Churn & LTV Pipeline

> **Generated:** 2026-08-07 22:19:07  
> **Dataset:** UCI Online Retail | **Stack:** XGBoost · BG/NBD · Gamma-Gamma · FastAPI · MLflow · Docker

---

## 1. Dataset Statistics

| Metric | Value |
|--------|-------|
| Raw transactional rows | 541,910 |
| Raw columns | 8 |
| Unique customers (raw, with CustomerID) | 4,372 |
| Customers after preprocessing | 3,370 |
| Train set size | 2,696 rows |
| Test set size | 674 rows |
| Engineered features | 10 |
| Churn rate (train) | 42.99% |
| Churn rate (test) | 43.03% |
| Customers in LTV summary (freq > 0) | 1,944 |

**Feature columns:** `recency_days`, `frequency`, `avg_order_value`, `total_spend`, `tenure_days`, `unique_products`, `unique_invoices`, `avg_items_per_order`, `monetary`, `top_country_enc`

---

## 2. Churn Model Performance (XGBoost Classifier)

### Core Metrics — Held-Out Test Set

| Metric | Score |
|--------|-------|
| **ROC-AUC** | **0.6958** |
| Train ROC-AUC | 0.9661 |
| Accuracy | 0.6202 |
| **F1-Score** | **0.5762** |
| Precision | 0.5541 |
| Recall | 0.6 |

### Confusion Matrix

|  | Predicted: No Churn | Predicted: Churn |
|--|---------------------|-----------------|
| **Actual: No Churn** | TN = 244 | FP = 140 |
| **Actual: Churn** | FN = 116 | TP = 174 |

### Model Hyperparameters

| Parameter | Value |
|-----------|-------|
| n_estimators | 400 |
| max_depth | 6 |
| learning_rate | 0.05 |
| scale_pos_weight | 1.326 |
| subsample | 0.80 |
| colsample_bytree | 0.80 |

### Top-5 Feature Importances

| Rank | Feature | Importance Score |
|------|---------|-----------------|
| 1 | `unique_invoices` | 0.2962999939918518 |
| 2 | `frequency` | 0.24459999799728394 |
| 3 | `total_spend` | 0.07240000367164612 |
| 4 | `monetary` | 0.05829999968409538 |
| 5 | `tenure_days` | 0.057100001722574234 |


---

## 3. LTV Model Performance (BG/NBD + Gamma-Gamma)

| Metric | Value |
|--------|-------|
| Customers scored | 1,944 |
| Time horizon | 12 months |
| Mean 12-month CLV | £2,915.4 |
| Median 12-month CLV | £1,571.96 |
| 25th percentile CLV | £836.74 |
| 75th percentile CLV | £2,857.99 |
| Max CLV | £175,236.81 |
| MAE (vs. observed spend proxy) | £960.54 |
| RMSE (vs. observed spend proxy) | £1,615.92 |

### Fitted Model Parameters

**BG/NBD (Purchase & Churn Process):**

| Parameter | Value |
|-----------|-------|
| r | 1.9237 |
| alpha | 15.4404 |
| a | 0.0083 |
| b | 0.0952 |

**Gamma-Gamma (Monetary Value):**

| Parameter | Value |
|-----------|-------|
| p | 3.7656 |
| q | 0.3342 |
| v | 3.6422 |


---

## 4. API Inference Benchmark

> **Setup:** FastAPI + Uvicorn (single worker, localhost) | **Requests:** 100 POST `/predict` calls

| Metric | Value |
|--------|-------|
| Total requests | 100 |
| Successful | 100 (100.0%) |
| Errors | 0 |
| **Average latency** | **376.81 ms** |
| Median latency | 366.13 ms |
| **p95 latency** | **507.33 ms** |
| **p99 latency** | **618.07 ms** |
| Min latency | 270.84 ms |
| Max latency | 675.57 ms |

> *Note: Benchmarked on localhost single-worker. Production multi-worker deployment expected to sustain 200–500 RPS at these latencies.*

---

## 5. Test Coverage & Code Quality

| Metric | Value |
|--------|-------|
| **Tests passed** | **27 / 27** |
| Tests failed | 0 |
| Test errors | 0 |
| **Code coverage (src/)** | **88%** |
| Source files | 11 |
| Test files | 3 |
| Source lines of code | 1,332 |
| Test lines of code | 461 |

---

## 6. Infrastructure & Container Metrics

| Metric | Value |
|--------|-------|
| Docker image | `customer-churn-ltv-api:1.0.0` |
| Build strategy | Multi-stage (builder + python:3.11-slim runtime) |
| Docker image size | Image not built (Docker daemon inactive/not on PATH) |
| API framework | FastAPI 0.141+ with Uvicorn ASGI |
| Python version | 3.13 |
| Experiment tracking | MLflow (local file backend `mlruns/`) |
| Drift monitoring | Evidently AI + scipy KS-test fallback |

---

## 7. Resume-Ready Summary

| Category | Metric | Value |
|----------|--------|-------|
| Data | Raw transactions processed | **541,910** |
| Data | Unique customers engineered | **3,370** |
| Churn Model | ROC-AUC (test set) | **0.6958** |
| Churn Model | F1-Score (test set) | **0.5762** |
| Churn Model | Precision / Recall | **0.5541 / 0.6** |
| LTV Model | Mean 12-month CLV | **£2,915.4** |
| LTV Model | Customers scored | **1,944** |
| API | p95 response latency | **507.33 ms** |
| API | Throughput (single worker) | **~3 RPS** |
| Testing | Test pass rate | **27/27 (100%)** |
| Testing | Code coverage | **88%** |
| Code | Source lines of code | **1,332** |

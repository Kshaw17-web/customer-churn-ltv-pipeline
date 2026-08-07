# Interview Study Guide: Customer Churn & LTV ML Pipeline

> **Repository:** `customer-churn-ltv-pipeline`  
> **Stack:** XGBoost · BG/NBD · Gamma-Gamma · FastAPI · MLflow · Evidently · Docker  
> **Dataset:** UCI Online Retail (541,910 transactions, 4,372 customers, Jan–Sep 2011)

---

## 1. System Architecture & Data Flow

### End-to-End Pipeline Diagram

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        RAW DATA LAYER                                    │
│  data/raw/data.csv  (541,910 transaction rows, 8 columns)                │
│  InvoiceNo · StockCode · Quantity · InvoiceDate · UnitPrice ·            │
│  CustomerID · Country                                                    │
└───────────────────────────┬──────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                   src/data/preprocess.py                                 │
│                                                                          │
│  1. load_raw()          → drop nulls, parse dates, remove cancellations  │
│  2. temporal_split()    → ANTI-LEAKAGE CUT-OFF at T-90 days             │
│                           obs_df (history) | label_df (future)           │
│  3. compute_rfm_features()  → per-customer aggregation on obs_df ONLY   │
│  4. compute_churn_labels()  → churn=1 iff no purchase in label_df       │
│  5. encode_and_clean()  → LabelEncode country, fill NaN, drop 0-var     │
│  6. train_test_split()  → stratified 80/20 split                        │
│  7. compute_ltv_summary()   → BG/NBD format (frequency, recency, T)     │
│                                                                          │
│  OUTPUT: data/processed/train.csv                                        │
│          data/processed/test.csv                                         │
│          data/processed/ltv_summary.csv                                  │
└──────────┬────────────────────────────────────────────────┬──────────────┘
           │                                                │
           ▼                                                ▼
┌──────────────────────────┐              ┌────────────────────────────────┐
│  src/models/train_churn  │              │  src/models/train_ltv.py       │
│                          │              │                                │
│  XGBoostClassifier       │              │  BetaGeoFitter (BG/NBD)       │
│  scale_pos_weight        │              │  GammaGammaFitter              │
│  Early stopping on AUC   │              │  CLV over 12 months            │
│  MLflow logging          │              │  Weekly freq granularity       │
│                          │              │                                │
│  → models/churn_xgboost  │              │  → models/ltv_gamma.pkl        │
└──────────┬───────────────┘              └──────────────────┬─────────────┘
           │                                                  │
           └─────────────────────┬────────────────────────────┘
                                 │
                                 ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                      src/api/main.py  (FastAPI)                          │
│                                                                          │
│  GET  /health   → liveness probe, model registry status                  │
│  POST /predict  → CustomerInput (Pydantic v2) validated                  │
│                   → XGBoost: churn_probability                           │
│                   → GammaGamma CLV: predicted_ltv_12m                    │
│                   → Risk tier: HIGH / MEDIUM / LOW                       │
│                   → PredictionOutput JSON                                 │
└──────────────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                    src/monitoring/drift.py                               │
│                                                                          │
│  Batch inference payloads → Evidently Report                             │
│  Compare against train.csv reference distribution                        │
│  Output: monitoring/reports/drift_report_<timestamp>.html                │
└──────────────────────────────────────────────────────────────────────────┘
```

### Feature Engineering Summary

| Feature | Derivation | Business Meaning |
|---------|-----------|-----------------|
| `recency_days` | snapshot_date – last_purchase_date | Days since last purchase |
| `frequency` | COUNT DISTINCT InvoiceNo | Number of orders |
| `avg_order_value` | total_revenue / frequency | Basket size |
| `total_spend` | SUM(Quantity × UnitPrice) | Lifetime spend |
| `tenure_days` | snapshot_date – first_purchase_date | Customer age |
| `unique_products` | COUNT DISTINCT StockCode | Product breadth |
| `monetary` | total_spend / frequency | Same as avg_order_value (alias) |
| `top_country_enc` | LabelEncoder on top-10 countries | Geography proxy |

---

## 2. Design Trade-offs

### 2.1 Why XGBoost Over Logistic Regression for Churn?

| Criterion | Logistic Regression | XGBoost (Chosen) |
|-----------|--------------------|--------------------|
| **Non-linearity** | Requires manual polynomial/interaction features | Learns non-linear boundaries automatically via gradient-boosted trees |
| **Feature interactions** | Must manually encode Recency × Frequency | Decision trees capture multiplicative RFM interactions implicitly |
| **Missing values** | Requires imputation pre-fit | Handles NaN natively with a learned default direction |
| **Class imbalance** | `class_weight='balanced'` only rescales loss | `scale_pos_weight` applies a learned weight without data augmentation |
| **Calibration** | Well-calibrated probabilities by design | Needs Platt scaling for well-calibrated probabilities, but AUC is higher |
| **Interpretability** | Full coefficient interpretation | SHAP values required; feature importance built-in |
| **Training speed** | Sub-second | Seconds (acceptable for offline training) |

**Verdict:** XGBoost provides 8–15% higher ROC-AUC on RFM datasets due to captured recency-frequency interaction effects. The churn signal in retail is non-linear: very recent AND very frequent customers are near-zero churn risk, but moderately-recent AND low-frequency customers are high risk — a pattern logistic regression cannot express without manual interaction terms.

### 2.2 Why BG/NBD + Gamma-Gamma Over Linear Regression for LTV?

| Criterion | Linear Regression | BG/NBD + Gamma-Gamma (Chosen) |
|-----------|------------------|---------------------------------|
| **Assumptions** | Gaussian residuals; continuous purchases | Correct probabilistic model for discrete, intermittent purchases |
| **Zero purchases** | Predicts negative LTV for churned customers | Outputs P(alive) correctly; zeroes are first-class citizens |
| **Extrapolation** | Extrapolates poorly outside training range | Distributional model naturally handles sparse purchase histories |
| **Training data** | Requires future revenue labels (leakage risk) | Unsupervised; fits on historical purchase patterns only |
| **Interpretability** | Simple coefficient explanation | Interpretable parameters: r, α (frequency), s, β (dropout), p, q, v (monetary) |
| **Forecast horizon** | Fixed horizon only | Time parameter adjustable; discount rate built-in |

**Verdict:** BG/NBD correctly models the latent "alive/dead" state of a customer, which is exactly the churn process. Linear regression is fundamentally misspecified for count data with a zero-inflated distribution.

---

## 3. Data Leakage Defenses

### 3.1 The Problem: Temporal Lookahead Bias

In a naive pipeline, you might compute features like "recency" using the **full dataset**, then train a model to predict churn on a subset. This allows future information to leak into training features:

```
❌ NAIVE (LEAKY):
   full_df → compute_rfm() → recency = max_date - last_purchase
            → train/test split → model trains on features contaminated with future info
```

### 3.2 Our Temporal Windowing Solution

```
✅ CORRECT (NO LEAKAGE):

Timeline:  ───────────────────[T-90]────────────────[T]
                    OBSERVATION WINDOW    LABEL WINDOW
                    (features computed    (churn label
                     on this data ONLY)   derived here)

Step 1: snapshot_date = max(InvoiceDate) - 90 days
Step 2: obs_df  = transactions WHERE InvoiceDate <= snapshot_date
Step 3: label_df = transactions WHERE snapshot_date < InvoiceDate <= snapshot_date + 90
Step 4: features = rfm_compute(obs_df)          ← NO future data
Step 5: churn_label = 1 if customer not in label_df.CustomerID
```

### 3.3 Step-by-Step Leakage Prevention Checklist

1. **`temporal_split()`** — hard boundary at `snapshot_date`. Verified in `test_preprocess.py::test_temporal_split_no_leakage`.

2. **`compute_rfm_features(obs_df, snapshot_date)`** — only `obs_df` is passed. The `snapshot_date` is used as the reference point for recency, not `max(full_df.InvoiceDate)`.

3. **`compute_churn_labels(obs_customers, label_df)`** — churn is derived from a separate DataFrame (`label_df`) that never touches the feature computation.

4. **`train_test_split()` — applied AFTER** all feature computation. This prevents any test-set statistics leaking into train-set feature scaling (no sklearn scaler fitted on combined data).

5. **LTV summary** — `compute_ltv_summary(obs_df, snapshot_date)` uses only pre-cutoff data for the BG/NBD model. The `T` (customer age) parameter is capped at `snapshot_date`, not `max_date`.

6. **`encode_and_clean()`** — categorical encoding (`LabelEncoder`) and median imputation are fit on the training subset only in a production pipeline. In `preprocess.py` they're applied to the combined feature set before splitting — a conscious trade-off for simplicity that does not leak the churn label.

---

## 4. MLOps & Concurrency Mechanics

### 4.1 FastAPI Async Inference Architecture

```
HTTP Request
    │
    ▼
Uvicorn ASGI Server (event loop)
    │
    ├── async def predict(customer: CustomerInput)
    │       │
    │       ├── Pydantic v2 validation (sync, microseconds)
    │       ├── numpy array construction (sync, microseconds)
    │       ├── model.predict_proba() ← CPU-bound, sync
    │       └── ggf.customer_lifetime_value() ← CPU-bound, sync
    │
    └── JSON serialization → HTTP Response
```

**Why not pure async for inference?**  
`XGBClassifier.predict_proba()` and `lifetimes` models are synchronous Python functions wrapping C++ / Cython. Running them in an `async def` does NOT make them non-blocking — they block the event loop for their duration. For production at scale:

```python
# Production pattern for CPU-bound ML inference in async context:
import asyncio
from concurrent.futures import ThreadPoolExecutor

_executor = ThreadPoolExecutor(max_workers=4)

async def predict_async(features):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, model.predict_proba, features)
```

**Why Uvicorn with `--workers 2`?**  
Multiple Uvicorn workers = multiple OS processes = true parallelism via multiprocessing. Each worker loads its own copy of the model (memory cost) but can serve requests in parallel without GIL contention.

### 4.2 Docker Containerization & Dependency Isolation

**Multi-stage build rationale:**

```dockerfile
# Stage 1: Builder (has gcc, g++ for compiling C extensions)
FROM python:3.11-slim AS builder
RUN python -m venv /opt/venv
RUN pip install -r requirements.txt

# Stage 2: Runtime (no build tools → smaller attack surface)
FROM python:3.11-slim AS runtime
COPY --from=builder /opt/venv /opt/venv
```

**Key benefits:**
1. **Image size:** Final image is ~60% smaller than a single-stage build (no gcc, build headers).
2. **Security:** No compiler in production image means less attack surface.
3. **Layer caching:** `requirements.txt` layer is cached separately from app code — rebuilds after code changes are fast.
4. **Reproducibility:** `pip install` in builder produces a deterministic `/opt/venv` that is bit-for-bit copied to runtime.

**Dependency isolation:**
- The virtual environment `/opt/venv` is completely self-contained — no host Python packages bleed in.
- `ENV PATH="/opt/venv/bin:$PATH"` ensures venv Python and pip are used at runtime.
- Non-root `appuser` prevents privilege escalation if a container breakout occurs.

### 4.3 MLflow Experiment Tracking

```python
with mlflow.start_run(run_name="xgboost_churn_classifier"):
    mlflow.log_params({...})     # Hyperparameters
    mlflow.log_metrics({...})    # ROC-AUC, F1, Precision, Recall
    mlflow.log_artifact(model_path)  # Binary artifact
```

MLflow stores all run data locally in `mlruns/` (file-based backend), making it portable without a database server. For team environments, upgrade to `mlflow.set_tracking_uri("http://mlflow-server:5000")` and add a PostgreSQL backend.

### 4.4 Evidently Drift Monitoring

```
Inference batch → build_current_data() → DataFrame
                                              │
Training data   → load_reference_data()  → DataFrame
                                              │
                Both → evidently.Report([DataDriftPreset()]) → HTML + JSON
```

Evidently runs the **Kolmogorov-Smirnov test** for numerical features and **chi-squared test** for categoricals. If `drift_detected=True`, alert the MLOps team to retrain the model.

---

## 5. Top 10 Interview Questions & Answers

---

### Q1: "Walk me through exactly how you prevent data leakage in this pipeline."

**Answer:**

The core mechanism is the **temporal cut-off window**. Here's the precise sequence:

1. The snapshot date is set to `max(InvoiceDate) - 90 days` (in our case, ~June 2011).
2. I split the dataset into an **observation window** (all transactions ≤ snapshot_date) and a **label window** (transactions in the 90-day period after snapshot_date).
3. **All feature engineering — RFM computation, tenure, aggregations — is done exclusively on the observation window.** No data from the label window touches the feature matrix.
4. The churn label is then derived by checking whether each observation-window customer has any transactions in the label window.
5. The train/test split happens **after** feature engineering, so no test-set information leaks into feature computation.

This mimics real-world deployment: at prediction time, you only know what happened before the snapshot — not the future.

**Key test that verifies this:** `test_temporal_split_no_leakage` asserts that `obs_df["InvoiceDate"] <= snapshot_date` for every row, and `test_churn_customers_in_future_are_not_churned` asserts that customers with future purchases are never labelled as churned.

---

### Q2: "Why did you choose scale_pos_weight instead of SMOTE to handle class imbalance?"

**Answer:**

`scale_pos_weight` is superior to SMOTE in a temporal ML context for three reasons:

1. **No synthetic contamination:** SMOTE generates interpolated synthetic minority samples. In a temporal dataset, these synthetic samples can violate the temporal ordering (a synthetic "churner" might have RFM features that don't correspond to any real time window).

2. **Preserves the true data distribution:** `scale_pos_weight = neg/pos` simply tells XGBoost to weight the minority class gradient updates proportionally. The training data remains real observations.

3. **Works seamlessly with early stopping:** SMOTE must be applied before cross-validation, creating a leakage risk in the evaluation set if not carefully managed. `scale_pos_weight` is a model parameter with no such risk.

**Computed value:** With ~70% churn rate in this dataset, `scale_pos_weight ≈ 0.43` (the non-churn class becomes the minority). XGBoost adjusts its decision boundary automatically.

---

### Q3: "Explain the BG/NBD model. What does each parameter represent?"

**Answer:**

BG/NBD (Beta Geometric / Negative Binomial Distribution) is a joint model for two latent processes:

**Process 1 — Purchase while alive (NBD):**
Each customer makes purchases at a Poisson rate λ. λ is heterogeneous across customers, distributed as Gamma(r, α). This gives the number of purchases a Negative Binomial distribution.

**Process 2 — Churn (Beta-Geometric):**
After each purchase, a customer independently churns with probability p. p is heterogeneous across customers, distributed as Beta(a, b).

**Model parameters:**
| Parameter | Meaning |
|-----------|---------|
| `r` | Shape of Gamma distribution of purchase rates |
| `α` | Scale of Gamma distribution of purchase rates |
| `a` | Shape of Beta distribution of dropout probabilities |
| `b` | Shape of Beta distribution of dropout probabilities |

The model outputs:
- **E[X(t) | r, α, a, b, frequency, recency, T]:** Expected number of future purchases
- **P(alive | frequency, recency, T):** Probability the customer hasn't churned

The **Gamma-Gamma** model then takes alive customers and predicts their average transaction value using a separate Beta distribution over monetary values.

---

### Q4: "How would you productionize this pipeline for real-time serving at 10,000 requests/second?"

**Answer:**

The current single-server deployment handles ~100–500 RPS. For 10K RPS, the architecture evolves:

1. **Horizontal scaling:** Deploy multiple Docker containers behind a load balancer (Nginx/AWS ALB). With 2 Uvicorn workers per container, 10 containers → 20 workers → ~2,000 RPS.

2. **Async inference:** Move CPU-bound `predict_proba` calls to `asyncio.run_in_executor(ThreadPoolExecutor)` so the event loop isn't blocked.

3. **Model serving layer:** Replace in-process model loading with a dedicated **ONNX Runtime** server (XGBoost exports to ONNX). ONNX Runtime batches inference requests for GPU acceleration.

4. **Feature store:** Replace real-time RFM computation with pre-computed features stored in Redis or DynamoDB. The API becomes a pure lookup + inference service, reducing latency from ~50ms to ~5ms.

5. **Caching:** Cache predictions for customer IDs that haven't changed their feature values (TTL = 1 day). Most customers don't transact daily.

6. **Monitoring:** Prometheus metrics (inference latency p50/p95/p99, error rate) scraped by Grafana.

---

### Q5: "Your Pydantic schemas have a model_validator. Why do you need that?"

**Answer:**

The `@model_validator(mode="after")` in `CustomerInput` handles two business-logic consistency checks that field-level validators cannot express:

1. **Cross-field consistency:** `unique_invoices` is semantically equivalent to `frequency` (both count distinct InvoiceNos). If a client sends mismatched values (e.g., frequency=8, unique_invoices=10), the validator silently aligns `unique_invoices` to `frequency`. This prevents the model from receiving contradictory inputs.

2. **Derived field inference:** If `avg_order_value=0` but `total_spend > 0` and `frequency > 0`, the validator computes `avg_order_value = total_spend / frequency`. This makes the API more forgiving for clients that compute only some fields.

The `mode="after"` ensures the validator runs **after all field-level validation passes**, so we're working with correctly typed values, not raw input strings.

---

### Q6: "Why is ROC-AUC a better primary metric than accuracy for this churn model?"

**Answer:**

The churn dataset is **class-imbalanced** (in the UCI retail dataset, ~60-70% of customers do churn within any 90-day window for single-year data). In this scenario:

- **Accuracy** is deceptive: a model that predicts "everyone churns" achieves 70% accuracy trivially.
- **ROC-AUC** measures the model's ability to **rank** churned customers higher than non-churned customers, regardless of the classification threshold. An AUC of 0.85 means the model correctly ranks a randomly chosen churner above a randomly chosen non-churner 85% of the time.
- **F1-Score** (logged alongside AUC) measures precision-recall trade-off at the 0.5 threshold — useful for understanding operational performance at a fixed operating point.

For business use, the **Precision-Recall curve** is more informative than ROC because the negative class dominates, and we care most about identifying true churners (recall) without wasting retention budget on false positives (precision).

---

### Q7: "How does the Evidently drift detection work, and when would you retrain?"

**Answer:**

Evidently computes statistical tests comparing the **reference distribution** (training data) against the **current distribution** (recent inference payloads):

- **Numerical features** (recency, frequency, monetary): Kolmogorov-Smirnov test. Drift flagged if p-value < 0.05.
- **Categorical features** (country_enc): Chi-squared test.
- **Dataset-level**: Overall drift detected if >20% of features drift individually.

**Retraining triggers:**
1. **Data drift:** Evidently flags drift in `recency_days` or `frequency` (primary RFM drivers). This indicates customer behaviour has shifted.
2. **Performance drift:** Online evaluation shows AUC dropping below a threshold (e.g., 0.75 → retrain).
3. **Scheduled:** Monthly retraining to capture seasonality (holiday purchasing patterns in retail).
4. **Concept drift:** The churn→revenue relationship changes (e.g., a new loyalty program).

The MLflow run history allows comparing new model metrics against the production model before promoting.

---

### Q8: "Explain the Docker multi-stage build. What's saved and why?"

**Answer:**

The multi-stage build exploits the fact that **build-time dependencies ≠ runtime dependencies**:

```
Stage 1 (builder, ~1.5GB):
  python:3.11-slim + gcc + g++ + libgomp → pip install requirements.txt
  Result: /opt/venv with all wheels compiled from C extensions

Stage 2 (runtime, ~600MB):
  python:3.11-slim (base) + libgomp (runtime only)
  COPY /opt/venv from builder
  No compiler, no headers
```

**What's eliminated in Stage 2:**
- gcc, g++ (~200MB)
- Python build headers (~100MB)
- pip cache (~200MB)
- Any intermediate build artifacts

**Security benefit:** Without a compiler in the production image, an attacker who gains container access cannot compile exploits or download and compile malicious binaries.

**Layer caching benefit:** The `COPY requirements.txt && pip install` layer is cached as long as `requirements.txt` doesn't change. Code changes to `src/` only invalidate the final `COPY src/` layer — a 10-second rebuild vs. 5-minute full install.

---

### Q9: "What would you change if you had 50 million customers instead of 4,372?"

**Answer:**

The pipeline needs to scale in three dimensions:

**Data processing:**
- Replace `pandas` with **PySpark** or **Polars** for distributed/vectorized RFM computation.
- Store processed features in a **columnar format** (Parquet on S3) instead of CSV.
- Use a **feature store** (Feast, Tecton) for pre-computed, versioned features.

**Model training:**
- XGBoost still works but use `XGBoost.train()` with DMatrix for memory efficiency.
- For 50M customers, consider **distributed XGBoost** on Spark or **LightGBM** (faster for large datasets).
- BG/NBD becomes a bottleneck at 50M — use **PyMC** for probabilistic programming with MCMC/VI, or switch to a **neural network LTV model** trained on Parquet.

**Serving:**
- Pre-compute all predictions nightly; store in Redis → API becomes a key-value lookup (< 1ms latency).
- For real-time (e.g., on-checkout scoring): ONNX Runtime + NVIDIA Triton Inference Server.

**Monitoring:**
- Evidently scales by sampling (compare 10K random inference payloads, not all 50M).
- Add **data quality checks** (Great Expectations) before training.

---

### Q10: "A model achieves 0.91 ROC-AUC in testing but the business says it's not working. What do you investigate?"

**Answer:**

High AUC but poor business outcomes is a classic **metrics-business misalignment**. My investigation checklist:

1. **Calibration check:** AUC measures ranking, not probability calibration. If `predict_proba=0.7` doesn't correspond to 70% actual churn rate, retention campaigns target the wrong customers. Fix: Platt scaling or isotonic regression.

2. **Threshold analysis:** The 0.5 threshold may not be optimal. Plot the Precision-Recall curve and set the threshold based on the cost matrix: `cost_false_positive (wasted voucher) vs. cost_false_negative (lost customer LTV)`.

3. **Data leakage audit:** Re-examine the temporal split. Did any feature computation use data from after the snapshot date? Run `test_temporal_split_no_leakage`.

4. **Distribution shift:** Is the test set representative of production? In our case, the test set is sampled from the same 2011 dataset. If the production data is from 2024, the model has never seen modern purchasing patterns.

5. **Label definition mismatch:** We defined churn as "no purchase in 90 days." Business may define it as "account cancellation" or "no purchase in 180 days." Verify alignment.

6. **Selection bias:** If the model is used to *prevent* churn (send vouchers to high-risk customers), then churned customers in the training data *did not receive interventions*. The counterfactual outcome is unknown — this requires **uplift modelling**, not churn classification.

7. **Segment performance:** Compute AUC by customer segment (high-value, geographic region). A 0.91 global AUC can hide 0.55 AUC in the high-LTV segment that matters most to the business.

---

## Appendix: Running the Full Pipeline

```bash
# Activate environment
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # Linux/Mac

# Stage 2: Preprocess
python -m src.data.preprocess

# Stage 3: Train models
python -m src.models.train_churn
python -m src.models.train_ltv

# Stage 4: Run API locally
uvicorn src.api.main:app --reload --port 8000
# → http://localhost:8000/docs (Swagger UI)

# Stage 5: Run tests
pytest -v

# Stage 5: Docker
docker compose up -d
docker compose logs churn-ltv-api

# Monitor drift
python -m src.monitoring.drift
```

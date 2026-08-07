"""
src/api/main.py
===============
Production FastAPI inference service for the Customer Churn & LTV Pipeline.

Endpoints:
    GET  /health          – liveness probe (Docker HEALTHCHECK / Kubernetes)
    POST /predict         – single-customer churn + LTV inference with SHAP drivers
    POST /predict/batch   – batch inference for up to 500 customers per call

Architecture notes:
    - Model loading is performed once during the ASGI lifespan startup event and
      stored in a module-level registry (``_model_registry``). This avoids
      per-request file I/O and keeps the explainer warm.
    - The Gamma-Gamma ``customer_lifetime_value`` call is CPU-bound and synchronous.
      For SLA-critical deployments, offload it to ``asyncio.run_in_executor``.
    - Lambda pickling restrictions in Python 3.13 prevent ``lifetimes`` objects from
      being serialised with joblib. The workaround is to persist only the ``params_``
      Series and reconstruct the fitter objects at load time.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    BatchPredictionInput,
    BatchPredictionOutput,
    CustomerInput,
    HealthResponse,
    PredictionOutput,
    RECOMMENDED_ACTIONS,
    RiskLevel,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

ROOT             = Path(__file__).resolve().parents[2]
CHURN_MODEL_PATH = ROOT / "models" / "churn_xgboost.pkl"
LTV_MODEL_PATH   = ROOT / "models" / "ltv_gamma.pkl"

CHURN_HIGH_THRESHOLD   = float(os.getenv("CHURN_HIGH_THRESHOLD",   "0.7"))
CHURN_MEDIUM_THRESHOLD = float(os.getenv("CHURN_MEDIUM_THRESHOLD", "0.4"))

_model_registry: dict[str, Any] = {}


def _load_churn_model() -> None:
    """Load the XGBoost churn model and build its SHAP explainer.

    Stores the raw model, the SHAP-aware ChurnPredictor, and the feature
    column list into ``_model_registry``.
    """
    if not CHURN_MODEL_PATH.exists():
        logger.warning("Churn model not found at %s. Run train_churn.py first.", CHURN_MODEL_PATH)
        _model_registry["churn_loaded"] = False
        return

    churn_artifact = joblib.load(CHURN_MODEL_PATH)
    raw_model      = churn_artifact["model"]
    feature_cols   = churn_artifact["feature_cols"]

    from src.models.predict import ChurnPredictor
    churn_predictor = ChurnPredictor(raw_model, feature_cols)

    _model_registry.update({
        "churn_model":     raw_model,
        "churn_predictor": churn_predictor,
        "feature_cols":    feature_cols,
        "churn_loaded":    True,
    })
    logger.info("Churn model + SHAP explainer loaded from %s", CHURN_MODEL_PATH)


def _load_ltv_model() -> None:
    """Load BG/NBD and Gamma-Gamma model parameters and reconstruct fitter objects.

    Parameters are persisted as plain dicts to avoid lambda pickling issues in
    the ``lifetimes`` library under Python 3.13.
    """
    if not LTV_MODEL_PATH.exists():
        logger.warning("LTV model not found at %s. Run train_ltv.py first.", LTV_MODEL_PATH)
        _model_registry["ltv_loaded"] = False
        return

    import pandas as pd
    from lifetimes import BetaGeoFitter, GammaGammaFitter

    ltv_artifact = joblib.load(LTV_MODEL_PATH)

    bgnbd_model = BetaGeoFitter()
    bgnbd_model.params_ = pd.Series(ltv_artifact["bgf_params"])
    bgnbd_model.predict = bgnbd_model.conditional_expected_number_of_purchases_up_to_time

    gamma_gamma_model = GammaGammaFitter()
    gamma_gamma_model.params_ = pd.Series(ltv_artifact["ggf_params"])

    _model_registry.update({
        "bgnbd_model":       bgnbd_model,
        "gamma_gamma_model": gamma_gamma_model,
        "ltv_time_horizon":  ltv_artifact["time_horizon_months"],
        "ltv_discount_rate": ltv_artifact["monthly_discount_rate"],
        "ltv_loaded":        True,
    })
    logger.info("LTV model loaded from %s", LTV_MODEL_PATH)


def _load_models() -> None:
    """Load all ML models into the module-level registry at startup."""
    _load_churn_model()
    _load_ltv_model()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """ASGI lifespan: load models on startup, release registry on shutdown."""
    logger.info("Starting up — loading ML models …")
    _load_models()
    yield
    logger.info("Shutting down — releasing model registry …")
    _model_registry.clear()


app = FastAPI(
    title="Customer Churn & LTV Prediction API",
    description=(
        "Production inference service combining an XGBoost churn classifier with "
        "a BG/NBD + Gamma-Gamma LTV model. Every prediction includes SHAP-derived "
        "top risk drivers for full explainability."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _classify_risk_level(churn_probability: float) -> RiskLevel:
    """Map a churn probability to a categorical risk tier.

    Thresholds are configurable via environment variables:
        CHURN_HIGH_THRESHOLD   (default 0.7)
        CHURN_MEDIUM_THRESHOLD (default 0.4)
    """
    if churn_probability >= CHURN_HIGH_THRESHOLD:
        return RiskLevel.HIGH
    if churn_probability >= CHURN_MEDIUM_THRESHOLD:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _predict_customer_ltv(customer: CustomerInput) -> float | None:
    """Estimate 12-month CLV using the BG/NBD + Gamma-Gamma models.

    Returns None when the LTV model is unavailable or the customer has
    insufficient purchase history (zero monetary value or frequency < 1).

    Args:
        customer: Validated customer feature payload.

    Returns:
        Predicted 12-month CLV in GBP, or None.
    """
    if not _model_registry.get("ltv_loaded"):
        return None
    if customer.monetary <= 0 or customer.frequency < 1:
        return None

    import pandas as pd

    try:
        clv_series = _model_registry["gamma_gamma_model"].customer_lifetime_value(
            _model_registry["bgnbd_model"],
            pd.Series([customer.frequency]),
            pd.Series([customer.recency_days / 7.0]),
            pd.Series([customer.tenure_days  / 7.0]),
            pd.Series([customer.monetary]),
            time=_model_registry["ltv_time_horizon"],
            discount_rate=_model_registry["ltv_discount_rate"],
            freq="W",
        )
        return float(round(clv_series.iloc[0], 2))
    except Exception as ltv_error:
        logger.warning("LTV prediction failed: %s", ltv_error)
        return None


def _run_single_inference(customer: CustomerInput) -> PredictionOutput:
    """Execute the full inference pipeline for one customer.

    Steps:
        1. Assemble feature vector from the CustomerInput payload.
        2. Obtain churn probability and SHAP drivers from ChurnPredictor.
        3. Estimate 12-month LTV via BG/NBD + Gamma-Gamma.
        4. Classify risk tier and resolve the recommended CRM action.

    Args:
        customer: Validated customer feature payload.

    Returns:
        Complete PredictionOutput with all fields populated.
    """
    feature_cols   = _model_registry["feature_cols"]
    feature_vector = np.array(
        [[getattr(customer, col, 0) for col in feature_cols]],
        dtype=np.float32,
    )

    churn_predictor = _model_registry.get("churn_predictor")
    if churn_predictor is not None:
        inference_result  = churn_predictor.predict(feature_vector)
        churn_probability = inference_result["churn_probability"]
        top_risk_drivers  = inference_result["top_risk_drivers"]
    else:
        churn_probability = float(_model_registry["churn_model"].predict_proba(feature_vector)[0, 1])
        top_risk_drivers  = []

    risk_level          = _classify_risk_level(churn_probability)
    recommended_action  = RECOMMENDED_ACTIONS.get(risk_level, "No Action")
    predicted_ltv_12m   = _predict_customer_ltv(customer)

    logger.info(
        "Prediction | customer=%s | churn_prob=%.4f | risk=%s | ltv=%.2f",
        customer.customer_id,
        churn_probability,
        risk_level.value,
        predicted_ltv_12m or 0.0,
    )

    return PredictionOutput(
        customer_id        = customer.customer_id,
        churn_probability  = round(churn_probability, 4),
        is_churn_risk      = churn_probability >= 0.5,
        predicted_ltv_12m  = predicted_ltv_12m,
        risk_level         = risk_level,
        recommended_action = recommended_action,
        top_risk_drivers   = top_risk_drivers,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Operations"],
    summary="Liveness probe",
)
async def health() -> HealthResponse:
    """Return service health status and model availability.

    Used by Docker HEALTHCHECK directives and Kubernetes liveness probes.
    Reports ``status: degraded`` when one or more models failed to load.
    """
    models_loaded = (
        _model_registry.get("churn_loaded", False)
        and _model_registry.get("ltv_loaded", False)
    )
    return HealthResponse(
        status        = "healthy" if models_loaded else "degraded",
        models_loaded = models_loaded,
    )


@app.post(
    "/predict",
    response_model=PredictionOutput,
    tags=["Inference"],
    summary="Predict churn probability, 12-month LTV, and SHAP risk drivers",
    status_code=status.HTTP_200_OK,
)
async def predict(customer: CustomerInput) -> PredictionOutput:
    """Run joint churn + LTV inference for a single customer.

    Returns a structured prediction including the churn probability, 12-month
    LTV estimate, risk tier, recommended CRM action, and top SHAP risk drivers.

    Raises:
        503 Service Unavailable: when the churn model has not been loaded.
    """
    if not _model_registry.get("churn_loaded"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Churn model not loaded. Run training scripts first.",
        )
    return _run_single_inference(customer)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionOutput,
    tags=["Inference"],
    summary="Batch inference for multiple customers in one request",
    status_code=status.HTTP_200_OK,
)
async def predict_batch(batch: BatchPredictionInput) -> BatchPredictionOutput:
    """Run joint churn + LTV inference for a list of customers (max 500).

    Each customer is processed independently through the full pipeline.
    Individual prediction failures are counted in ``errors`` but do not abort
    the batch — partial results are always returned.

    Raises:
        503 Service Unavailable: when the churn model has not been loaded.
    """
    if not _model_registry.get("churn_loaded"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Churn model not loaded. Run training scripts first.",
        )

    prediction_results: list[PredictionOutput] = []
    error_count = 0

    for customer in batch.customers:
        try:
            prediction_results.append(_run_single_inference(customer))
        except Exception as inference_error:
            logger.error(
                "Batch inference failed for customer=%s: %s",
                customer.customer_id,
                inference_error,
            )
            error_count += 1

    logger.info(
        "Batch complete | total=%d | success=%d | errors=%d",
        len(batch.customers),
        len(prediction_results),
        error_count,
    )

    return BatchPredictionOutput(
        predictions = prediction_results,
        total       = len(batch.customers),
        errors      = error_count,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )

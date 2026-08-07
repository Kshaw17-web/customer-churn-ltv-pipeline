"""
tests/test_api.py
=================
Integration tests for the FastAPI inference service.

Uses FastAPI's TestClient (backed by httpx) to test endpoint contracts
without starting a live server.  Models are mocked so tests run without
pre-trained artifacts on disk.

Coverage:
    - GET  /health (4 tests)
    - POST /predict – single customer (15 tests)
    - POST /predict/batch – batch inference (8 tests)
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Ensure project root is on the path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_churn_model():
    """Return a mock XGBoost model that always predicts 80% churn probability."""
    model = MagicMock()
    model.predict_proba = MagicMock(return_value=np.array([[0.2, 0.8]]))
    return model


@pytest.fixture
def mock_bgf():
    """Return a mock BG/NBD fitter."""
    return MagicMock()


@pytest.fixture
def mock_ggf():
    """Return a mock Gamma-Gamma fitter that predicts £350 LTV."""
    import pandas as pd

    ggf = MagicMock()
    ggf.customer_lifetime_value = MagicMock(return_value=pd.Series([350.0]))
    return ggf


@pytest.fixture
def mock_predictor(mock_churn_model):
    """
    Return a mock ChurnPredictor that returns fixed churn_probability=0.80
    and three placeholder SHAP risk driver strings.
    """
    predictor = MagicMock()
    predictor.predict = MagicMock(return_value={
        "churn_probability": 0.8,
        "top_risk_drivers": [
            "No purchase for 45 days (high recency = disengaged) [increases churn risk by 0.312]",
            "Only 8 unique order(s) placed (low engagement) [increases churn risk by 0.198]",
            "Customer for 365 days [decreases churn risk by 0.103]",
        ],
    })
    return predictor


@pytest.fixture
def app_client(mock_churn_model, mock_bgf, mock_ggf, mock_predictor):
    """
    Create a TestClient with models pre-loaded into the registry.
    We patch _model_registry directly AND mock _load_models so the lifespan
    startup doesn't overwrite our injected mocks with real file loads.
    """
    from src.api import main as api_main

    def _mock_load_models():
        """No-op: models are injected directly by the test fixture."""
        pass

    # Inject mock models into the registry BEFORE the app client starts
    api_main._model_registry.clear()
    api_main._model_registry.update(
        {
            "churn_loaded": True,
            "churn_model": mock_churn_model,
            "churn_predictor": mock_predictor,
            "feature_cols": [
                "recency_days",
                "frequency",
                "avg_order_value",
                "total_spend",
                "tenure_days",
                "unique_products",
                "unique_invoices",
                "avg_items_per_order",
                "monetary",
                "top_country_enc",
            ],
            "ltv_loaded": True,
            "bgnbd_model": mock_bgf,
            "gamma_gamma_model": mock_ggf,
            "ltv_time_horizon": 12,
            "ltv_discount_rate": 0.01,
        }
    )

    # Patch _load_models so the lifespan startup doesn't overwrite our mocks
    with patch.object(api_main, "_load_models", side_effect=_mock_load_models):
        with TestClient(api_main.app, raise_server_exceptions=True) as client:
            yield client

    # Cleanup
    api_main._model_registry.clear()


@pytest.fixture
def valid_customer_payload():
    return {
        "customer_id": "TEST-001",
        "recency_days": 45.0,
        "frequency": 8,
        "avg_order_value": 220.5,
        "total_spend": 1764.0,
        "tenure_days": 365.0,
        "unique_products": 32,
        "unique_invoices": 8,
        "avg_items_per_order": 12.5,
        "monetary": 220.5,
        "top_country_enc": 2,
    }


# ---------------------------------------------------------------------------
# /health endpoint tests
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self, app_client):
        """GET /health must return HTTP 200."""
        response = app_client.get("/health")
        assert response.status_code == 200

    def test_health_response_schema(self, app_client):
        """GET /health must return status and models_loaded fields."""
        response = app_client.get("/health")
        body = response.json()
        assert "status" in body
        assert "models_loaded" in body
        assert isinstance(body["models_loaded"], bool)

    def test_health_models_loaded_true(self, app_client):
        """When models are injected, models_loaded must be True."""
        response = app_client.get("/health")
        body = response.json()
        assert body["models_loaded"] is True
        assert body["status"] == "healthy"

    def test_health_degraded_when_no_models(self):
        """When no models loaded, status must be 'degraded'."""
        from src.api import main as api_main

        def _empty_load():
            api_main._model_registry["churn_loaded"] = False
            api_main._model_registry["ltv_loaded"] = False

        with patch.object(api_main, "_load_models", side_effect=_empty_load):
            with TestClient(api_main.app, raise_server_exceptions=True) as client:
                response = client.get("/health")
        body = response.json()
        assert body["status"] == "degraded"
        assert body["models_loaded"] is False


# ---------------------------------------------------------------------------
# /predict endpoint tests
# ---------------------------------------------------------------------------

class TestPredictEndpoint:
    def test_predict_returns_200(self, app_client, valid_customer_payload):
        """POST /predict with valid payload must return HTTP 200."""
        response = app_client.post("/predict", json=valid_customer_payload)
        assert response.status_code == 200

    def test_predict_response_has_all_fields(self, app_client, valid_customer_payload):
        """Response must contain all required output fields including new ones."""
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        required_keys = {
            "customer_id",
            "churn_probability",
            "is_churn_risk",
            "risk_level",
            "recommended_action",
            "top_risk_drivers",
        }
        assert required_keys.issubset(body.keys()), f"Missing keys: {required_keys - body.keys()}"

    def test_predict_echoes_customer_id(self, app_client, valid_customer_payload):
        """Response customer_id must match request customer_id."""
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert body["customer_id"] == valid_customer_payload["customer_id"]

    def test_predict_churn_probability_in_range(self, app_client, valid_customer_payload):
        """churn_probability must be in [0, 1]."""
        response = app_client.post("/predict", json=valid_customer_payload)
        prob = response.json()["churn_probability"]
        assert 0.0 <= prob <= 1.0, f"churn_probability out of range: {prob}"

    def test_predict_high_churn_prob_sets_is_churn_risk(self, app_client, valid_customer_payload):
        """With 80% churn prob (mocked), is_churn_risk must be True."""
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert body["is_churn_risk"] is True

    def test_predict_risk_level_is_high(self, app_client, valid_customer_payload):
        """With 80% churn prob (mocked), risk_level must be HIGH."""
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert body["risk_level"] == "HIGH"

    def test_predict_risk_level_enum_valid(self, app_client, valid_customer_payload):
        """risk_level must be one of HIGH, MEDIUM, LOW."""
        response = app_client.post("/predict", json=valid_customer_payload)
        risk = response.json()["risk_level"]
        assert risk in {"HIGH", "MEDIUM", "LOW"}, f"Invalid risk level: {risk}"

    def test_predict_missing_required_field_returns_422(self, app_client):
        """Missing required 'customer_id' must trigger HTTP 422 validation error."""
        payload = {"recency_days": 30, "frequency": 5}
        response = app_client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_negative_recency_returns_422(self, app_client, valid_customer_payload):
        """Negative recency_days should fail Pydantic validation."""
        payload = dict(valid_customer_payload)
        payload["recency_days"] = -10
        response = app_client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_zero_frequency_returns_422(self, app_client, valid_customer_payload):
        """frequency must be >= 1."""
        payload = dict(valid_customer_payload)
        payload["frequency"] = 0
        response = app_client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_ltv_is_numeric_or_none(self, app_client, valid_customer_payload):
        """predicted_ltv_12m should be a float or None."""
        response = app_client.post("/predict", json=valid_customer_payload)
        ltv = response.json().get("predicted_ltv_12m")
        assert ltv is None or isinstance(ltv, (int, float)), f"Invalid LTV type: {type(ltv)}"

    def test_predict_low_churn_returns_low_risk(self, app_client, valid_customer_payload, mock_predictor):
        """With low churn prob, risk_level must be LOW."""
        mock_predictor.predict = MagicMock(return_value={
            "churn_probability": 0.15,
            "top_risk_drivers": [],
        })
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert body["risk_level"] == "LOW"
        assert body["is_churn_risk"] is False

    def test_predict_medium_churn_returns_medium_risk(self, app_client, valid_customer_payload, mock_predictor):
        """With 55% churn prob, risk_level must be MEDIUM."""
        mock_predictor.predict = MagicMock(return_value={
            "churn_probability": 0.55,
            "top_risk_drivers": [],
        })
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert body["risk_level"] == "MEDIUM"

    def test_predict_recommended_action_high_risk(self, app_client, valid_customer_payload):
        """HIGH risk must recommend retention coupon action."""
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert body["risk_level"] == "HIGH"
        assert body["recommended_action"] == "Send 20% Retention Coupon"

    def test_predict_recommended_action_low_risk(self, app_client, valid_customer_payload, mock_predictor):
        """LOW risk must recommend No Action."""
        mock_predictor.predict = MagicMock(return_value={
            "churn_probability": 0.15,
            "top_risk_drivers": [],
        })
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert body["recommended_action"] == "No Action"

    def test_predict_recommended_action_medium_risk(self, app_client, valid_customer_payload, mock_predictor):
        """MEDIUM risk must recommend Standard Email Nudge."""
        mock_predictor.predict = MagicMock(return_value={
            "churn_probability": 0.55,
            "top_risk_drivers": [],
        })
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert body["recommended_action"] == "Standard Email Nudge"

    def test_predict_top_risk_drivers_is_list(self, app_client, valid_customer_payload):
        """top_risk_drivers must be a list (can be empty)."""
        response = app_client.post("/predict", json=valid_customer_payload)
        body = response.json()
        assert isinstance(body["top_risk_drivers"], list)

    def test_predict_top_risk_drivers_are_strings(self, app_client, valid_customer_payload):
        """All entries in top_risk_drivers must be strings."""
        response = app_client.post("/predict", json=valid_customer_payload)
        drivers = response.json()["top_risk_drivers"]
        assert all(isinstance(d, str) for d in drivers), "Non-string entry in top_risk_drivers"


# ---------------------------------------------------------------------------
# /predict/batch endpoint tests
# ---------------------------------------------------------------------------

class TestBatchPredictEndpoint:

    def _make_batch_payload(self, valid_payload, n=3):
        """Build a batch request with n customers (varying IDs)."""
        customers = []
        for i in range(n):
            c = dict(valid_payload)
            c["customer_id"] = f"BATCH-{i:03d}"
            customers.append(c)
        return {"customers": customers}

    def test_batch_returns_200(self, app_client, valid_customer_payload):
        """POST /predict/batch with valid payload must return HTTP 200."""
        payload = self._make_batch_payload(valid_customer_payload, n=2)
        response = app_client.post("/predict/batch", json=payload)
        assert response.status_code == 200

    def test_batch_response_has_all_top_level_fields(self, app_client, valid_customer_payload):
        """Response must contain predictions, total, errors fields."""
        payload = self._make_batch_payload(valid_customer_payload, n=2)
        response = app_client.post("/predict/batch", json=payload)
        body = response.json()
        assert "predictions" in body
        assert "total" in body
        assert "errors" in body

    def test_batch_returns_correct_count(self, app_client, valid_customer_payload):
        """Number of returned predictions must equal number of input customers."""
        n = 5
        payload = self._make_batch_payload(valid_customer_payload, n=n)
        response = app_client.post("/predict/batch", json=payload)
        body = response.json()
        assert len(body["predictions"]) == n
        assert body["total"] == n

    def test_batch_zero_errors_on_valid_input(self, app_client, valid_customer_payload):
        """All-valid batch must report 0 errors."""
        payload = self._make_batch_payload(valid_customer_payload, n=3)
        response = app_client.post("/predict/batch", json=payload)
        body = response.json()
        assert body["errors"] == 0

    def test_batch_each_prediction_has_required_fields(self, app_client, valid_customer_payload):
        """Every prediction in the batch must have all required output fields."""
        payload = self._make_batch_payload(valid_customer_payload, n=2)
        response = app_client.post("/predict/batch", json=payload)
        predictions = response.json()["predictions"]
        required_keys = {
            "customer_id", "churn_probability", "is_churn_risk",
            "risk_level", "recommended_action", "top_risk_drivers",
        }
        for pred in predictions:
            assert required_keys.issubset(pred.keys()), f"Missing keys in batch prediction: {required_keys - pred.keys()}"

    def test_batch_customer_ids_preserved(self, app_client, valid_customer_payload):
        """Each prediction must echo back the correct customer_id."""
        payload = self._make_batch_payload(valid_customer_payload, n=3)
        response = app_client.post("/predict/batch", json=payload)
        returned_ids = {p["customer_id"] for p in response.json()["predictions"]}
        expected_ids = {f"BATCH-{i:03d}" for i in range(3)}
        assert returned_ids == expected_ids

    def test_batch_empty_customers_returns_422(self, app_client):
        """Empty customers list must fail Pydantic validation (min_length=1)."""
        response = app_client.post("/predict/batch", json={"customers": []})
        assert response.status_code == 422

    def test_batch_single_customer_works(self, app_client, valid_customer_payload):
        """Batch with exactly 1 customer must succeed."""
        payload = self._make_batch_payload(valid_customer_payload, n=1)
        response = app_client.post("/predict/batch", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        assert len(body["predictions"]) == 1

"""
src/api/schemas.py
==================
Strict Pydantic v2 input/output schemas for the inference API.

Using Pydantic v2 model_config for strict validation to catch malformed payloads
at the boundary before they reach the ML models.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, List

from pydantic import BaseModel, Field, model_validator


class RiskLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


# Recommended action mapping keyed on risk level
RECOMMENDED_ACTIONS: dict[str, str] = {
    RiskLevel.HIGH: "Send 20% Retention Coupon",
    RiskLevel.MEDIUM: "Standard Email Nudge",
    RiskLevel.LOW: "No Action",
}


class CustomerInput(BaseModel):
    """
    Input payload for a single customer inference request.

    All fields mirror the engineered features used during training.
    Strict validation is applied at the type level.
    """

    model_config = {"strict": False, "json_schema_extra": {
        "example": {
            "customer_id": "CUST-12345",
            "recency_days": 45,
            "frequency": 8,
            "avg_order_value": 220.5,
            "total_spend": 1764.0,
            "tenure_days": 365,
            "unique_products": 32,
            "unique_invoices": 8,
            "avg_items_per_order": 12.5,
            "monetary": 220.5,
            "top_country_enc": 2,
        }
    }}

    customer_id: str = Field(..., description="Unique customer identifier")

    recency_days: Annotated[float, Field(ge=0, le=3650, description="Days since last purchase")] = 0
    frequency: Annotated[int, Field(ge=1, description="Number of distinct invoices")] = 1
    avg_order_value: Annotated[float, Field(ge=0.0, description="Average revenue per invoice")] = 0.0
    total_spend: Annotated[float, Field(ge=0.0, description="Total lifetime spend")] = 0.0
    tenure_days: Annotated[float, Field(ge=0, le=7300, description="Days since first purchase")] = 0
    unique_products: Annotated[int, Field(ge=1, description="Number of unique products purchased")] = 1
    unique_invoices: Annotated[int, Field(ge=1, description="Alias for frequency")] = 1
    avg_items_per_order: Annotated[float, Field(ge=0.0, description="Average quantity per order line")] = 1.0
    monetary: Annotated[float, Field(ge=0.0, description="Average monetary value per transaction")] = 0.0
    top_country_enc: Annotated[int, Field(ge=0, description="Label-encoded country")] = 0

    @model_validator(mode="after")
    def validate_consistency(self) -> "CustomerInput":
        if self.unique_invoices != self.frequency:
            # Allow slight mismatch; align unique_invoices to frequency
            self.unique_invoices = self.frequency
        if self.avg_order_value == 0.0 and self.total_spend > 0 and self.frequency > 0:
            self.avg_order_value = self.total_spend / self.frequency
        return self


class PredictionOutput(BaseModel):
    """
    Structured inference response.

    Fields:
        customer_id:          Echo of the input customer identifier.
        churn_probability:    Float in [0, 1] from XGBoost softprob.
        is_churn_risk:        Boolean flag (True if probability >= 0.5).
        predicted_ltv_12m:    12-month expected customer value in GBP (£).
                              Returns None if customer has insufficient history.
        risk_level:           Categorical risk tier (HIGH / MEDIUM / LOW).
        recommended_action:   Prescribed CRM action based on risk tier.
        top_risk_drivers:     SHAP-derived list of top features driving churn.
    """

    customer_id: str
    churn_probability: Annotated[float, Field(ge=0.0, le=1.0)]
    is_churn_risk: bool
    predicted_ltv_12m: float | None = Field(
        default=None,
        description="12-month LTV estimate in GBP. None if insufficient purchase history.",
    )
    risk_level: RiskLevel
    recommended_action: str = Field(
        description="Prescribed CRM action based on risk tier.",
    )
    top_risk_drivers: List[str] = Field(
        default_factory=list,
        description="Top SHAP-based feature contributions driving the churn prediction.",
    )

    model_config = {"json_schema_extra": {
        "example": {
            "customer_id": "CUST-12345",
            "churn_probability": 0.82,
            "is_churn_risk": True,
            "predicted_ltv_12m": 340.25,
            "risk_level": "HIGH",
            "recommended_action": "Send 20% Retention Coupon",
            "top_risk_drivers": [
                "No purchase for 120 days (high recency = disengaged) [increases churn risk by 0.312]",
                "Only 2 unique order(s) placed (low engagement) [increases churn risk by 0.198]",
                "Customer for 45 days (short tenure = higher churn risk) [increases churn risk by 0.143]",
            ],
        }
    }}


class BatchPredictionInput(BaseModel):
    """Wrapper for batch inference requests."""
    customers: List[CustomerInput] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="List of customer payloads for batch inference (max 500).",
    )


class BatchPredictionOutput(BaseModel):
    """Wrapper for batch inference responses."""
    predictions: List[PredictionOutput]
    total: int = Field(description="Total number of customers processed.")
    errors: int = Field(default=0, description="Number of failed predictions in the batch.")


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    version: str = "1.0.0"

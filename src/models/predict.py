"""
src/models/predict.py
=====================
Centralised inference logic with SHAP explainability.

ChurnPredictor wraps an XGBoost classifier with a shap.TreeExplainer built
once at construction time. On every call to ``predict()``, SHAP values are
computed and the top-N feature contributions are returned as human-readable
natural-language strings, enabling explainability at zero cost per request.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FEATURE_EXPLANATIONS: dict[str, Any] = {
    "recency_days":        lambda v: f"No purchase for {int(v)} days (high recency = disengaged)",
    "frequency":           lambda v: f"Only {int(v)} unique order(s) placed (low engagement)",
    "avg_order_value":     lambda v: (
        f"Average order value £{v:.2f} (low spend per visit)" if v < 100
        else f"Average order value £{v:.2f}"
    ),
    "total_spend":         lambda v: f"Total lifetime spend £{v:.2f}",
    "tenure_days":         lambda v: (
        f"Customer for {int(v)} days (short tenure = higher churn risk)" if v < 180
        else f"Customer for {int(v)} days"
    ),
    "unique_products":     lambda v: (
        f"Purchased {int(v)} unique product(s) (narrow basket = lower stickiness)" if v < 5
        else f"Purchased {int(v)} unique product(s)"
    ),
    "unique_invoices":     lambda v: f"{int(v)} total invoice(s) (low transaction count)",
    "avg_items_per_order": lambda v: f"Average {v:.1f} item(s) per order",
    "monetary":            lambda v: f"Average transaction value £{v:.2f}",
    "top_country_enc":     lambda v: f"Customer location segment {int(v)}",
}


class ChurnPredictor:
    """XGBoost churn classifier with per-prediction SHAP explainability.

    The SHAP TreeExplainer is constructed once during initialisation (expensive)
    and reused across all subsequent calls to ``predict()``. If the SHAP library
    is unavailable or the model is incompatible, explainability degrades silently
    to an empty list — inference is never blocked.

    Usage::

        predictor = ChurnPredictor(model, feature_cols)
        result = predictor.predict(feature_vector)
        # result["churn_probability"] -> 0.82
        # result["top_risk_drivers"]  -> ["No purchase for 120 days ...", ...]
    """

    def __init__(self, model: Any, feature_cols: list[str]) -> None:
        self.model       = model
        self.feature_cols = feature_cols
        self._shap_explainer: Any | None = self._build_shap_explainer()

    def _build_shap_explainer(self) -> Any | None:
        """Construct a SHAP TreeExplainer once; return None on any failure."""
        try:
            import shap
            return shap.TreeExplainer(self.model)
        except Exception:
            return None

    def _extract_top_shap_drivers(
        self,
        feature_vector: np.ndarray,
        top_n: int = 3,
    ) -> list[str]:
        """Rank features by |SHAP value| and return the top-N as readable strings.

        Args:
            feature_vector: Shape (1, n_features) input array.
            top_n:          Number of drivers to return.

        Returns:
            List of human-readable explanation strings, e.g.
            ``["No purchase for 120 days … [increases churn risk by 0.312]"]``.
        """
        if self._shap_explainer is None:
            return []

        try:
            raw_shap_values = self._shap_explainer.shap_values(feature_vector)

            if isinstance(raw_shap_values, list):
                positive_class_shap = raw_shap_values[1][0]
            else:
                positive_class_shap = raw_shap_values[0]

            top_indices = np.argsort(np.abs(positive_class_shap))[::-1][:top_n]

            driver_strings: list[str] = []
            for feature_index in top_indices:
                feature_name  = self.feature_cols[feature_index]
                feature_value = float(feature_vector[0, feature_index])
                shap_value    = float(positive_class_shap[feature_index])

                description_fn = FEATURE_EXPLANATIONS.get(feature_name)
                description    = description_fn(feature_value) if description_fn else f"{feature_name}: {feature_value:.2f}"

                direction = "increases" if shap_value > 0 else "decreases"
                driver_strings.append(
                    f"{description} [{direction} churn risk by {abs(shap_value):.3f}]"
                )

            return driver_strings

        except Exception:
            return []

    def predict(
        self,
        feature_vector: np.ndarray,
        top_n_drivers: int = 3,
    ) -> dict[str, Any]:
        """Run churn inference and extract SHAP-based risk drivers.

        Args:
            feature_vector: Shape (1, n_features) numpy array.
            top_n_drivers:  Number of SHAP risk drivers to surface.

        Returns:
            Dict with keys:
                ``churn_probability`` – float in [0, 1]
                ``top_risk_drivers``  – list of human-readable explanation strings
        """
        churn_probability = float(self.model.predict_proba(feature_vector)[0, 1])
        top_risk_drivers  = self._extract_top_shap_drivers(feature_vector, top_n=top_n_drivers)

        return {
            "churn_probability": round(churn_probability, 4),
            "top_risk_drivers":  top_risk_drivers,
        }

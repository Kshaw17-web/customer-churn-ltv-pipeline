"""
src/models/train_ltv.py
=======================
BG/NBD + Gamma-Gamma Customer Lifetime Value model using the ``lifetimes`` library.

Design rationale:
- BG/NBD (Beta Geometric / Negative Binomial Distribution) models purchase
  frequency and latent churn jointly under a probabilistic framework.
- Gamma-Gamma models the monetary value distribution conditioned on a customer
  being "alive", allowing revenue estimation independently of churn probability.
- This probabilistic approach is preferred over regression because:
    1. It correctly handles zero-inflated purchase frequency.
    2. It provides interpretable outputs (P(alive), expected purchases).
    3. It does not require labelled churn data (unsupervised training).
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import joblib
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT             = Path(__file__).resolve().parents[2]
LTV_SUMMARY_PATH = ROOT / "data" / "processed" / "ltv_summary.csv"
MODEL_PATH       = ROOT / "models" / "ltv_gamma.pkl"

TIME_HORIZON_MONTHS  = 12
MONTHLY_DISCOUNT_RATE = 0.01


def load_ltv_summary(path: Path = LTV_SUMMARY_PATH) -> pd.DataFrame:
    """Load the pre-computed RFM-T summary and filter to repeat purchasers.

    BG/NBD requires frequency > 0 (at least one repeat purchase after the first).
    """
    repeat_purchasers_df = pd.read_csv(path, index_col="CustomerID")
    repeat_purchasers_df = repeat_purchasers_df[repeat_purchasers_df["frequency"] > 0].copy()
    logger.info("LTV summary loaded: %d repeat purchasers", len(repeat_purchasers_df))
    return repeat_purchasers_df


def fit_bgnbd_model(
    ltv_summary_df: pd.DataFrame,
    penalizer_coef: float = 0.01,
) -> BetaGeoFitter:
    """Fit a BG/NBD model to estimate expected number of future purchases.

    Args:
        ltv_summary_df: RFM-T summary with columns frequency, recency, T.
        penalizer_coef: L2 regularisation coefficient for the MLE optimiser.

    Returns:
        Fitted BetaGeoFitter instance.
    """
    logger.info("Fitting BG/NBD model …")
    bgnbd_model = BetaGeoFitter(penalizer_coef=penalizer_coef)
    bgnbd_model.fit(
        ltv_summary_df["frequency"],
        ltv_summary_df["recency"],
        ltv_summary_df["T"],
        verbose=False,
    )
    logger.info(
        "BG/NBD fit complete | params: %s",
        {k: round(v, 4) for k, v in bgnbd_model.params_.items()},
    )
    return bgnbd_model


def fit_gamma_gamma_model(
    ltv_summary_df: pd.DataFrame,
    penalizer_coef: float = 0.01,
) -> GammaGammaFitter:
    """Fit a Gamma-Gamma model to estimate average transaction value.

    Only customers with positive monetary_value are used, as required by the model.

    Args:
        ltv_summary_df: RFM-T summary with columns frequency, monetary_value.
        penalizer_coef: L2 regularisation coefficient for the MLE optimiser.

    Returns:
        Fitted GammaGammaFitter instance.
    """
    logger.info("Fitting Gamma-Gamma model …")
    positive_monetary_df = ltv_summary_df[ltv_summary_df["monetary_value"] > 0].copy()

    gamma_gamma_model = GammaGammaFitter(penalizer_coef=penalizer_coef)
    gamma_gamma_model.fit(
        positive_monetary_df["frequency"],
        positive_monetary_df["monetary_value"],
        verbose=False,
    )
    logger.info(
        "Gamma-Gamma fit complete | params: %s",
        {k: round(v, 4) for k, v in gamma_gamma_model.params_.items()},
    )
    return gamma_gamma_model


def compute_customer_lifetime_value(
    bgnbd_model: BetaGeoFitter,
    gamma_gamma_model: GammaGammaFitter,
    ltv_summary_df: pd.DataFrame,
    prediction_months: int = TIME_HORIZON_MONTHS,
) -> pd.Series:
    """Compute Customer Lifetime Value using the BG/NBD + Gamma-Gamma framework.

    CLV = (expected_purchases × average_order_value) discounted over ``prediction_months``.

    Args:
        bgnbd_model:       Fitted BG/NBD purchase-frequency model.
        gamma_gamma_model: Fitted Gamma-Gamma monetary-value model.
        ltv_summary_df:    Customer RFM-T summary table.
        prediction_months: Forecast horizon in calendar months.

    Returns:
        pd.Series of CLV estimates indexed by CustomerID.
    """
    valid_customers_df = ltv_summary_df[ltv_summary_df["monetary_value"] > 0].copy()

    clv_series = gamma_gamma_model.customer_lifetime_value(
        bgnbd_model,
        valid_customers_df["frequency"],
        valid_customers_df["recency"],
        valid_customers_df["T"],
        valid_customers_df["monetary_value"],
        time=prediction_months,
        discount_rate=MONTHLY_DISCOUNT_RATE,
        freq="W",
    )
    logger.info("CLV computed | mean=£%.2f | median=£%.2f", clv_series.mean(), clv_series.median())
    return clv_series


def train(
    summary_path: Path = LTV_SUMMARY_PATH,
    model_path: Path = MODEL_PATH,
) -> dict:
    """Fit the BG/NBD and Gamma-Gamma models and persist the parameter artifact.

    Model parameters (not fitted objects) are serialised to avoid Python
    version-specific lambda pickling errors in the ``lifetimes`` library.

    Returns:
        Dict containing bgf_params, ggf_params, clv_sample, and forecast metadata.
    """
    ltv_summary_df = load_ltv_summary(summary_path)

    bgnbd_model       = fit_bgnbd_model(ltv_summary_df)
    gamma_gamma_model = fit_gamma_gamma_model(ltv_summary_df)

    clv_series = compute_customer_lifetime_value(bgnbd_model, gamma_gamma_model, ltv_summary_df)

    def _params_to_dict(params) -> dict:
        return params.to_dict() if hasattr(params, "to_dict") else dict(params)

    artifact = {
        "bgf_params":            _params_to_dict(bgnbd_model.params_),
        "ggf_params":            _params_to_dict(gamma_gamma_model.params_),
        "clv_sample":            clv_series.head(10).to_dict(),
        "time_horizon_months":   TIME_HORIZON_MONTHS,
        "monthly_discount_rate": MONTHLY_DISCOUNT_RATE,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    logger.info("LTV model saved → %s", model_path)

    return artifact


if __name__ == "__main__":
    train()

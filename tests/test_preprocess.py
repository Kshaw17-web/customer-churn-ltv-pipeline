"""
tests/test_preprocess.py
========================
Unit tests for the data preprocessing and RFM feature engineering pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def raw_transactions() -> pd.DataFrame:
    """Minimal synthetic transaction dataset matching the UCI Online Retail schema."""
    return pd.DataFrame(
        {
            "InvoiceNo": ["A001", "A001", "A002", "A003", "A004", "A005"],
            "StockCode": ["P1", "P2", "P1", "P3", "P2", "P1"],
            "Description": ["Widget A", "Widget B", "Widget A", "Widget C", "Widget B", "Widget A"],
            "Quantity": [2, 1, 3, 2, 1, 4],
            "InvoiceDate": pd.to_datetime(
                [
                    "2011-01-10",
                    "2011-01-10",
                    "2011-02-15",
                    "2011-03-20",
                    "2011-06-01",
                    "2011-08-10",
                ]
            ),
            "UnitPrice": [10.0, 20.0, 10.0, 15.0, 20.0, 10.0],
            "CustomerID": ["C1", "C1", "C2", "C1", "C2", "C3"],
            "Country": ["United Kingdom", "United Kingdom", "Germany", "United Kingdom", "Germany", "France"],
        }
    )


@pytest.fixture
def snapshot_date() -> pd.Timestamp:
    return pd.Timestamp("2011-07-01")


# ---------------------------------------------------------------------------
# Tests: temporal_split
# ---------------------------------------------------------------------------

def test_temporal_split_no_leakage(raw_transactions, snapshot_date):
    """Observation window must contain ONLY transactions before the cut-off."""
    from src.data.preprocess import temporal_split

    obs_df, label_df = temporal_split(
        raw_transactions, observation_end=snapshot_date, churn_window_days=90
    )

    assert (obs_df["InvoiceDate"] <= snapshot_date).all(), (
        "Observation window contains future transactions – lookahead bias!"
    )
    assert (label_df["InvoiceDate"] > snapshot_date).all(), (
        "Label window contains pre-cutoff transactions."
    )


def test_temporal_split_coverage(raw_transactions, snapshot_date):
    """Every transaction must appear in exactly one of the two windows."""
    from src.data.preprocess import temporal_split

    obs_df, label_df = temporal_split(
        raw_transactions, observation_end=snapshot_date, churn_window_days=90
    )

    obs_invoices = set(obs_df.index)
    label_invoices = set(label_df.index)
    assert obs_invoices.isdisjoint(label_invoices), "Transactions appear in both windows."


# ---------------------------------------------------------------------------
# Tests: compute_rfm_features
# ---------------------------------------------------------------------------

def test_rfm_recency_is_nonnegative(raw_transactions, snapshot_date):
    """Recency days must be >= 0 for all customers."""
    from src.data.preprocess import compute_rfm_features

    obs_df = raw_transactions[raw_transactions["InvoiceDate"] <= snapshot_date].copy()
    obs_df["Revenue"] = obs_df["Quantity"] * obs_df["UnitPrice"]
    feature_df = compute_rfm_features(obs_df, snapshot_date=snapshot_date)

    assert (feature_df["recency_days"] >= 0).all(), "Negative recency detected."


def test_rfm_frequency_equals_unique_invoices(raw_transactions, snapshot_date):
    """Frequency should count unique InvoiceNos, not transaction lines."""
    from src.data.preprocess import compute_rfm_features

    obs_df = raw_transactions[raw_transactions["InvoiceDate"] <= snapshot_date].copy()
    obs_df["Revenue"] = obs_df["Quantity"] * obs_df["UnitPrice"]
    feature_df = compute_rfm_features(obs_df, snapshot_date=snapshot_date)

    for _, row in feature_df.iterrows():
        cid = row["CustomerID"]
        expected_freq = obs_df[obs_df["CustomerID"] == cid]["InvoiceNo"].nunique()
        assert row["frequency"] == expected_freq, (
            f"Customer {cid}: expected frequency={expected_freq}, got={row['frequency']}"
        )


def test_rfm_monetary_is_positive(raw_transactions, snapshot_date):
    """Monetary value (avg_order_value) must be > 0 for all customers."""
    from src.data.preprocess import compute_rfm_features

    obs_df = raw_transactions[raw_transactions["InvoiceDate"] <= snapshot_date].copy()
    obs_df["Revenue"] = obs_df["Quantity"] * obs_df["UnitPrice"]
    feature_df = compute_rfm_features(obs_df, snapshot_date=snapshot_date)

    assert (feature_df["avg_order_value"] > 0).all(), "Non-positive avg_order_value found."


def test_rfm_tenure_geq_recency(raw_transactions, snapshot_date):
    """
    A customer's tenure must always be >= their recency.
    (First purchase must be before or equal to last purchase.)
    """
    from src.data.preprocess import compute_rfm_features

    obs_df = raw_transactions[raw_transactions["InvoiceDate"] <= snapshot_date].copy()
    obs_df["Revenue"] = obs_df["Quantity"] * obs_df["UnitPrice"]
    feature_df = compute_rfm_features(obs_df, snapshot_date=snapshot_date)

    assert (feature_df["tenure_days"] >= feature_df["recency_days"]).all(), (
        "tenure_days < recency_days for some customers – impossible."
    )


# ---------------------------------------------------------------------------
# Tests: compute_churn_labels
# ---------------------------------------------------------------------------

def test_churn_label_binary(raw_transactions, snapshot_date):
    """Churn labels must be strictly 0 or 1."""
    from src.data.preprocess import compute_rfm_features, compute_churn_labels, temporal_split

    obs_df, label_df = temporal_split(
        raw_transactions, observation_end=snapshot_date, churn_window_days=90
    )
    obs_df["Revenue"] = obs_df["Quantity"] * obs_df["UnitPrice"]
    feature_df = compute_rfm_features(obs_df, snapshot_date=snapshot_date)
    labels = compute_churn_labels(feature_df["CustomerID"], label_df)

    assert set(labels.unique()).issubset({0, 1}), f"Labels contain non-binary values: {labels.unique()}"


def test_churn_customers_in_future_are_not_churned(raw_transactions, snapshot_date):
    """
    Customers with purchases in the label window must have churn = 0.
    This is the core anti-leakage correctness check.
    """
    from src.data.preprocess import compute_rfm_features, compute_churn_labels, temporal_split

    obs_df, label_df = temporal_split(
        raw_transactions, observation_end=snapshot_date, churn_window_days=90
    )
    obs_df["Revenue"] = obs_df["Quantity"] * obs_df["UnitPrice"]
    feature_df = compute_rfm_features(obs_df, snapshot_date=snapshot_date)
    labels = compute_churn_labels(feature_df["CustomerID"], label_df)

    future_customers = set(label_df["CustomerID"].unique())
    for cid, label in labels.items():
        if cid in future_customers:
            assert label == 0, (
                f"Customer {cid} bought in the future but is labelled as churned!"
            )


# ---------------------------------------------------------------------------
# Tests: encode_and_clean
# ---------------------------------------------------------------------------

def test_no_nulls_after_encoding():
    """After encoding and cleaning, there should be no NaN values in numeric columns."""
    from src.data.preprocess import encode_and_clean

    df = pd.DataFrame(
        {
            "CustomerID": ["C1", "C2"],
            "recency_days": [10.0, np.nan],
            "frequency": [3, 2],
            "total_spend": [np.nan, 100.0],
            "top_country": ["United Kingdom", "Germany"],
        }
    )
    cleaned = encode_and_clean(df)
    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
    assert cleaned[numeric_cols].isnull().sum().sum() == 0, "NaN values remain after cleaning."


def test_zero_variance_columns_dropped():
    """Columns with zero variance should be automatically removed."""
    from src.data.preprocess import encode_and_clean

    df = pd.DataFrame(
        {
            "CustomerID": ["C1", "C2", "C3"],
            "feature_a": [1.0, 2.0, 3.0],
            "zero_var": [5.0, 5.0, 5.0],  # zero variance
            "top_country": ["United Kingdom", "Germany", "France"],
        }
    )
    cleaned = encode_and_clean(df)
    assert "zero_var" not in cleaned.columns, "Zero-variance column was not dropped."

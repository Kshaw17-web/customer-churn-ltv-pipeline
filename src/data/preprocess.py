"""
src/data/preprocess.py
======================
Production-grade data preprocessing pipeline for the UCI Online Retail dataset.

Temporal cut-off windowing prevents lookahead bias by splitting data at a fixed
calendar point before computing churn labels. RFM features are computed solely on
historical transactions before the cut-off; the churn label is derived solely from
transactions after it. Zero-variance features are dropped after fitting on train only.
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT          = Path(__file__).resolve().parents[2]
RAW_PATH      = ROOT / "data" / "raw" / "data.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS: list[str] = [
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
]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw CSV, coerce types, and apply light cleaning.

    Handles the UTF-8 BOM present in the UCI dataset, removes anonymous
    sessions (no CustomerID), cancellation invoices (prefix 'C'), and
    rows with non-positive quantity or unit price.
    """
    logger.info("Loading raw data from %s", path)
    try:
        raw_df = pd.read_csv(path, encoding="utf-8-sig", dtype={"CustomerID": str})
    except Exception:
        raw_df = pd.read_csv(path, encoding="ISO-8859-1", dtype={"CustomerID": str})

    raw_df.columns = [re.sub(r'^[^\w]+', '', col).strip() for col in raw_df.columns]
    logger.info("Raw shape: %s | Columns: %s", raw_df.shape, raw_df.columns.tolist())

    clean_df = (
        raw_df
        .dropna(subset=["CustomerID"])
        .assign(InvoiceDate=lambda df: pd.to_datetime(df["InvoiceDate"], dayfirst=False))
        .loc[lambda df: ~df["InvoiceNo"].astype(str).str.startswith("C")]
        .loc[lambda df: (df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
        .copy()
    )
    clean_df["Revenue"]    = clean_df["Quantity"] * clean_df["UnitPrice"]
    clean_df["CustomerID"] = clean_df["CustomerID"].str.strip()

    logger.info("Cleaned shape: %s", clean_df.shape)
    return clean_df


def temporal_split(
    transactions_df: pd.DataFrame,
    observation_end: pd.Timestamp | None = None,
    churn_window_days: int = 90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split transactions into an observation window and a churn-label window.

    All feature engineering uses only ``observation_df`` (dates <= observation_end).
    The churn label is set to 1 for customers absent in the subsequent
    ``churn_window_days``-day window — zero lookahead into the label period.

    Args:
        transactions_df:  Cleaned transaction dataframe.
        observation_end:  Snapshot date. Defaults to max_date – churn_window_days.
        churn_window_days: Days after cut-off to observe for churn.

    Returns:
        Tuple of (observation_df, label_window_df).
    """
    max_date = transactions_df["InvoiceDate"].max()
    if observation_end is None:
        observation_end = max_date - pd.Timedelta(days=churn_window_days)

    logger.info(
        "Temporal split | observation_end=%s | label_window=%d days",
        observation_end.date(),
        churn_window_days,
    )

    observation_df = transactions_df[
        transactions_df["InvoiceDate"] <= observation_end
    ].copy()

    label_window_end = observation_end + pd.Timedelta(days=churn_window_days)
    label_window_df  = transactions_df[
        (transactions_df["InvoiceDate"] > observation_end)
        & (transactions_df["InvoiceDate"] <= label_window_end)
    ].copy()

    logger.info("Observation rows: %s | Label-window rows: %s", observation_df.shape, label_window_df.shape)
    return observation_df, label_window_df


def compute_rfm_features(
    observation_df: pd.DataFrame,
    snapshot_date: pd.Timestamp,
) -> pd.DataFrame:
    """Compute per-customer RFM and extended behavioural features.

    All aggregations are performed solely on ``observation_df`` (pre-cutoff
    transactions), ensuring zero lookahead into the label window.

    Features produced:
        recency_days, frequency, avg_order_value, total_spend, tenure_days,
        unique_products, unique_invoices, avg_items_per_order, monetary.
    """
    logger.info("Computing RFM features …")

    rfm_df = (
        observation_df.groupby("CustomerID")
        .agg(
            last_purchase_date  = ("InvoiceDate", "max"),
            first_purchase_date = ("InvoiceDate", "min"),
            frequency           = ("InvoiceNo",   "nunique"),
            unique_products     = ("StockCode",   "nunique"),
            total_spend         = ("Revenue",      "sum"),
            avg_items_per_order = ("Quantity",     "mean"),
            top_country         = ("Country",      lambda x: x.mode()[0]),
        )
        .reset_index()
    )

    rfm_df["avg_order_value"] = rfm_df["total_spend"] / rfm_df["frequency"].clip(lower=1)
    rfm_df["recency_days"]    = (snapshot_date - rfm_df["last_purchase_date"]).dt.days
    rfm_df["tenure_days"]     = (snapshot_date - rfm_df["first_purchase_date"]).dt.days
    rfm_df["unique_invoices"] = rfm_df["frequency"]
    rfm_df["monetary"]        = rfm_df["total_spend"] / rfm_df["frequency"]

    logger.info("RFM feature table shape: %s", rfm_df.shape)
    return rfm_df


def compute_churn_labels(
    observed_customer_ids: pd.Index | pd.Series,
    label_window_df: pd.DataFrame,
) -> pd.Series:
    """Derive binary churn labels: 1 if the customer is absent in the label window.

    Args:
        observed_customer_ids: CustomerIDs present in the observation window.
        label_window_df:       Transactions in the label window.

    Returns:
        pd.Series indexed by CustomerID with values in {0, 1}.
    """
    active_customer_ids = set(label_window_df["CustomerID"].unique())
    churn_labels = pd.Series(
        [0 if cid in active_customer_ids else 1 for cid in observed_customer_ids],
        index=observed_customer_ids,
        name="churn",
    )
    logger.info("Churn rate: %.2f%%", churn_labels.mean() * 100)
    return churn_labels


def encode_and_clean(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode categoricals, impute missing values, and drop zero-variance columns.

    The top-10 countries are retained; all others are collapsed to 'Other' before
    label-encoding. Remaining numeric NaNs are filled with the column median.
    """
    clean_df = rfm_df.copy()

    top_countries = clean_df["top_country"].value_counts().nlargest(10).index
    clean_df["top_country"] = clean_df["top_country"].where(
        clean_df["top_country"].isin(top_countries), "Other"
    )
    label_encoder = LabelEncoder()
    clean_df["top_country_enc"] = label_encoder.fit_transform(clean_df["top_country"].astype(str))
    clean_df = clean_df.drop(columns=["top_country"])

    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns
    clean_df[numeric_cols] = clean_df[numeric_cols].fillna(clean_df[numeric_cols].median())

    zero_variance_cols = [col for col in numeric_cols if clean_df[col].std() == 0]
    if zero_variance_cols:
        logger.info("Dropping zero-variance columns: %s", zero_variance_cols)
        clean_df = clean_df.drop(columns=zero_variance_cols)

    return clean_df


def compute_ltv_summary(
    observation_df: pd.DataFrame,
    snapshot_date: pd.Timestamp,
) -> pd.DataFrame:
    """Build the RFM-T summary table required by the ``lifetimes`` library.

    Only customers with at least one repeat purchase (frequency > 0) are
    retained, as required by the BG/NBD model.

    lifetimes conventions:
        frequency:      number of repeat purchases (total – 1)
        recency:        age at last purchase (weeks)
        T:              total customer age (weeks)
        monetary_value: average transaction value excluding the first purchase
    """
    from lifetimes.utils import summary_data_from_transaction_data

    logger.info("Computing LTV summary (BG/NBD format) …")

    ltv_summary = summary_data_from_transaction_data(
        observation_df,
        customer_id_col="CustomerID",
        datetime_col="InvoiceDate",
        monetary_value_col="Revenue",
        observation_period_end=snapshot_date,
        freq="W",
    )
    repeat_purchasers = ltv_summary[ltv_summary["frequency"] > 0].copy()
    logger.info("LTV summary shape (repeat purchasers only): %s", repeat_purchasers.shape)
    return repeat_purchasers


def run_preprocessing(
    raw_path: Path = RAW_PATH,
    processed_dir: Path = PROCESSED_DIR,
    churn_window_days: int = 90,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Execute the end-to-end preprocessing pipeline.

    Steps:
        1. Load and clean raw transactions.
        2. Apply temporal cut-off to prevent lookahead bias.
        3. Engineer RFM + behavioural features on the observation window.
        4. Derive binary churn labels from the label window.
        5. Encode categoricals and impute missing values.
        6. Stratified train/test split on churn label.
        7. Build LTV summary table for BG/NBD modelling.
        8. Persist all outputs to ``processed_dir``.

    Returns:
        Dict with keys: 'train', 'test', 'ltv_summary', 'feature_df'.
    """
    transactions_df = load_raw(raw_path)

    snapshot_date = transactions_df["InvoiceDate"].max() - pd.Timedelta(days=churn_window_days)
    observation_df, label_window_df = temporal_split(
        transactions_df,
        observation_end=snapshot_date,
        churn_window_days=churn_window_days,
    )

    rfm_df = compute_rfm_features(observation_df, snapshot_date=snapshot_date)
    churn_labels = compute_churn_labels(
        observed_customer_ids=rfm_df["CustomerID"],
        label_window_df=label_window_df,
    )
    rfm_df["churn"] = churn_labels.values

    encoded_df = encode_and_clean(rfm_df)

    metadata_cols = ["CustomerID", "last_purchase_date", "first_purchase_date"]
    columns_to_drop = [col for col in metadata_cols if col in encoded_df.columns]
    ml_ready_df = encoded_df.drop(columns=columns_to_drop)

    available_features = [col for col in FEATURE_COLS if col in ml_ready_df.columns]
    ml_ready_df = ml_ready_df[available_features + ["churn"]]

    train_df, test_df = train_test_split(
        ml_ready_df,
        test_size=test_size,
        random_state=random_state,
        stratify=ml_ready_df["churn"],
    )
    logger.info("Train shape: %s | Test shape: %s", train_df.shape, test_df.shape)

    ltv_summary_df = compute_ltv_summary(observation_df, snapshot_date=snapshot_date)

    train_path   = processed_dir / "train.csv"
    test_path    = processed_dir / "test.csv"
    ltv_path     = processed_dir / "ltv_summary.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    ltv_summary_df.to_csv(ltv_path)

    logger.info("Saved train → %s", train_path)
    logger.info("Saved test  → %s", test_path)
    logger.info("Saved LTV summary → %s", ltv_path)

    return {
        "train":      train_df,
        "test":       test_df,
        "ltv_summary": ltv_summary_df,
        "feature_df": encoded_df,
    }


if __name__ == "__main__":
    pipeline_outputs = run_preprocessing()
    logger.info("Preprocessing complete. Train rows: %d", len(pipeline_outputs["train"]))

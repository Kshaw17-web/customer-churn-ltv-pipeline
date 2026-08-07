"""
src/monitoring/drift.py
=======================
Data drift detection using Evidently AI.

Compares incoming inference payloads (current data) against the training
baseline (reference data) to detect statistical distribution shifts.

Drift monitoring is critical in production because:
- RFM distributions shift seasonally (e.g., holiday spikes in recency/frequency).
- Customer behaviour changes post-campaign or after market disruption.
- Silent drift causes model degradation without raising obvious application errors.

Strategy: Evidently 0.4.x is tried first; a scipy KS-test fallback is used when
Evidently is unavailable, ensuring monitoring continuity in minimal environments.
"""

from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

ROOT                  = Path(__file__).resolve().parents[2]
REFERENCE_DATA_PATH   = ROOT / "data" / "processed" / "train.csv"
REPORTS_DIR           = ROOT / "monitoring" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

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


def load_reference_data(path: Path = REFERENCE_DATA_PATH) -> pd.DataFrame:
    """Load the training baseline (reference distribution) for drift comparison."""
    reference_df     = pd.read_csv(path)
    available_cols   = [col for col in FEATURE_COLS if col in reference_df.columns]
    return reference_df[available_cols]


def build_current_dataframe(inference_payloads: list[dict]) -> pd.DataFrame:
    """Convert a list of inference request dicts into a schema-matched DataFrame.

    Args:
        inference_payloads: List of raw customer feature dicts from the API.

    Returns:
        DataFrame containing only the recognised feature columns.
    """
    payload_df     = pd.DataFrame(inference_payloads)
    available_cols = [col for col in FEATURE_COLS if col in payload_df.columns]
    return payload_df[available_cols]


def _run_evidently_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    report_name: str,
) -> dict:
    """Execute Evidently DataDriftPreset and return a parsed summary dict.

    Args:
        reference_df: Training baseline distribution.
        current_df:   Recent inference payload distribution.
        report_name:  Filename prefix for the saved HTML report.

    Returns:
        Drift summary dict (see ``_parse_evidently_report`` for schema).
    """
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    from evidently.metrics import DatasetDriftMetric

    drift_report = Report(metrics=[DataDriftPreset(), DatasetDriftMetric()])
    drift_report.run(reference_data=reference_df, current_data=current_df)

    html_path = REPORTS_DIR / f"{report_name}.html"
    drift_report.save_html(str(html_path))
    logger.info("Drift report saved → %s", html_path)

    return _parse_evidently_report(drift_report.as_dict(), list(reference_df.columns))


def _run_scipy_ks_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
) -> dict:
    """Fallback drift detection using the two-sample Kolmogorov-Smirnov test.

    A feature is considered drifted when KS p-value < 0.05.
    Overall drift is flagged when > 20% of features are individually drifted.

    Args:
        reference_df: Training baseline distribution.
        current_df:   Current inference distribution.

    Returns:
        Drift summary dict with per-feature KS statistics.
    """
    from scipy import stats

    drift_summary: dict = {
        "drift_detected":   False,
        "drifted_count":    0,
        "total_features":   len(reference_df.columns),
        "drifted_features": [],
        "feature_details":  {},
        "method":           "scipy_ks_fallback",
    }

    for column_name in reference_df.columns:
        if column_name not in current_df.columns:
            continue
        ks_statistic, p_value = stats.ks_2samp(
            reference_df[column_name].dropna(),
            current_df[column_name].dropna(),
        )
        is_drifted = p_value < 0.05
        drift_summary["feature_details"][column_name] = {
            "drift_detected": is_drifted,
            "drift_score":    round(ks_statistic, 4),
            "p_value":        round(p_value, 4),
            "stattest":       "ks_2samp",
        }
        if is_drifted:
            drift_summary["drifted_features"].append(column_name)
            drift_summary["drifted_count"] += 1

    drift_threshold      = len(reference_df.columns) * 0.2
    drift_summary["drift_detected"] = drift_summary["drifted_count"] > drift_threshold
    return drift_summary


def _parse_evidently_report(report_dict: dict, feature_cols: list[str]) -> dict:
    """Parse an Evidently 0.4.x report dict into a concise drift summary.

    Args:
        report_dict:  Raw dict returned by ``Report.as_dict()``.
        feature_cols: List of feature names expected in the report.

    Returns:
        Normalised drift summary dict.
    """
    drift_summary: dict = {
        "drift_detected":   False,
        "drifted_count":    0,
        "total_features":   len(feature_cols),
        "drifted_features": [],
        "feature_details":  {},
    }

    try:
        for metric in report_dict.get("metrics", []):
            metric_result = metric.get("result", {})

            if "dataset_drift" in metric_result:
                drift_summary["drift_detected"] = metric_result["dataset_drift"]
                drift_summary["drifted_count"]  = metric_result.get("number_of_drifted_columns", 0)

            if "drift_detected" in metric_result and "column_name" in metric_result:
                column_name = metric_result["column_name"]
                is_drifted  = metric_result["drift_detected"]
                drift_summary["feature_details"][column_name] = {
                    "drift_detected": is_drifted,
                    "drift_score":    metric_result.get("drift_score"),
                    "stattest":       metric_result.get("stattest_name"),
                }
                if is_drifted:
                    drift_summary["drifted_features"].append(column_name)

    except Exception as parse_error:
        logger.warning("Failed to parse Evidently drift report: %s", parse_error)

    return drift_summary


def run_drift_report(
    current_data: pd.DataFrame,
    reference_data: pd.DataFrame | None = None,
    report_name: str | None = None,
) -> dict:
    """Compare current inference data against the training baseline for drift.

    Tries Evidently first; falls back to scipy KS test when Evidently is
    unavailable. Saves a JSON summary alongside the optional HTML report.

    Args:
        current_data:   DataFrame of recent inference payloads.
        reference_data: Training baseline. Loaded from disk when None.
        report_name:    Output filename prefix (auto-generated when None).

    Returns:
        Dict with keys: drift_detected, drifted_count, total_features,
        drifted_features, feature_details, method.
    """
    if reference_data is None:
        reference_data = load_reference_data()

    shared_cols  = [col for col in FEATURE_COLS
                    if col in reference_data.columns and col in current_data.columns]
    reference_df = reference_data[shared_cols].copy()
    current_df   = current_data[shared_cols].copy()

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_name = report_name or f"drift_report_{timestamp}"

    drift_summary: dict | None = None

    try:
        drift_summary = _run_evidently_drift(reference_df, current_df, report_name)
        drift_summary["method"] = "evidently"
    except Exception as evidently_error:
        logger.warning("Evidently drift failed (%s), falling back to scipy KS test.", evidently_error)

    if drift_summary is None:
        try:
            drift_summary = _run_scipy_ks_drift(reference_df, current_df)
        except Exception as scipy_error:
            logger.error("scipy fallback also failed: %s", scipy_error)
            drift_summary = {
                "drift_detected":   False,
                "drifted_count":    0,
                "total_features":   len(shared_cols),
                "drifted_features": [],
                "feature_details":  {},
                "error":            str(scipy_error),
            }

    json_report_path = REPORTS_DIR / f"{report_name}.json"
    with open(json_report_path, "w") as report_file:
        json.dump(drift_summary, report_file, indent=2)

    if drift_summary.get("drift_detected"):
        logger.warning(
            "DATA DRIFT DETECTED in %d / %d features!",
            drift_summary["drifted_count"],
            len(shared_cols),
        )
    else:
        logger.info("No significant drift detected.")

    return drift_summary


def monitor_batch(
    inference_payloads: list[dict],
    report_name: str | None = None,
) -> dict:
    """Run a drift report from a list of raw inference request payloads.

    Convenience wrapper that handles DataFrame construction before calling
    ``run_drift_report``.

    Usage::

        from src.monitoring.drift import monitor_batch
        summary = monitor_batch([c.model_dump() for c in batch.customers])

    Args:
        inference_payloads: List of raw customer feature dicts from the API.
        report_name:        Optional filename prefix for the saved report.

    Returns:
        Drift summary dict (see ``run_drift_report``).
    """
    current_df = build_current_dataframe(inference_payloads)
    return run_drift_report(current_df, report_name=report_name)


if __name__ == "__main__":
    logger.info("Running demo drift check (reference vs. 20%% sample of itself) …")
    reference_df = load_reference_data()
    sample_df    = reference_df.sample(frac=0.2, random_state=99)
    demo_summary = run_drift_report(
        current_data=sample_df,
        reference_data=reference_df,
        report_name="demo_drift",
    )
    print(json.dumps(demo_summary, indent=2))

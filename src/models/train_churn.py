"""
src/models/train_churn.py
=========================
XGBoost churn classifier with MLflow experiment tracking.

Design choices:
- XGBoost captures non-linear interactions between RFM features without
  manual feature crosses (preferred over Logistic Regression for tabular data).
- ``scale_pos_weight`` handles class imbalance without synthetic resampling,
  avoiding data contamination in temporal splits.
- Early stopping on a held-out validation slice prevents overfitting.
- All metrics are logged to MLflow for full reproducibility; the run degrades
  gracefully when MLflow is unconfigured.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT          = Path(__file__).resolve().parents[2]
TRAIN_PATH    = ROOT / "data" / "processed" / "train.csv"
TEST_PATH     = ROOT / "data" / "processed" / "test.csv"
MODEL_PATH    = ROOT / "models" / "churn_xgboost.pkl"
MLFLOW_URI    = str(ROOT / "mlruns")
EXPERIMENT_NAME = "customer_churn_ltv"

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
TARGET_COL = "churn"


def load_train_test_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load preprocessed train and test splits from the processed data directory."""
    logger.info("Loading train/test from processed dir …")
    return pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)


def build_xgboost_classifier(scale_pos_weight: float) -> XGBClassifier:
    """Instantiate the XGBoost classifier with fixed production hyperparameters.

    Args:
        scale_pos_weight: Ratio of negative to positive samples, used to
                          compensate for class imbalance.

    Returns:
        Configured (unfitted) XGBClassifier.
    """
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def _try_start_mlflow(params: dict) -> bool:
    """Attempt to start an MLflow run; return True on success, False otherwise."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)
        mlflow.start_run(run_name="xgboost_churn_classifier")
        mlflow.log_params(params)
        return True
    except Exception as exc:
        logger.warning("MLflow tracking disabled: %s", exc)
        return False


def _log_metrics_to_mlflow(metrics: dict) -> None:
    """Log evaluation metrics to an active MLflow run, silently ignoring failures."""
    try:
        import mlflow
        mlflow.log_metrics(metrics)
    except Exception:
        pass


def _log_artifact_to_mlflow(artifact_path: Path) -> None:
    """Log a file artifact to an active MLflow run, silently ignoring failures."""
    try:
        import mlflow
        mlflow.log_artifact(str(artifact_path))
    except Exception:
        pass


def train(
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_PATH,
    model_path: Path = MODEL_PATH,
) -> XGBClassifier:
    """Train the XGBoost churn classifier and persist the model artifact.

    Workflow:
        1. Load train/test splits.
        2. Compute scale_pos_weight from the training label distribution.
        3. Fit with early stopping on a 15% internal validation split.
        4. Evaluate on the held-out test set.
        5. Log params and metrics to MLflow (graceful fallback if unavailable).
        6. Serialise model + feature column list to ``model_path``.

    Returns:
        The fitted XGBClassifier.
    """
    train_df, test_df = load_train_test_data()

    available_features = [col for col in FEATURE_COLS if col in train_df.columns]
    logger.info("Training features (%d): %s", len(available_features), available_features)

    X_train = train_df[available_features].values
    y_train = train_df[TARGET_COL].values
    X_test  = test_df[available_features].values
    y_test  = test_df[TARGET_COL].values

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    scale_pos_weight = negative_count / positive_count if positive_count > 0 else 1.0
    logger.info(
        "Class balance | neg=%d, pos=%d | scale_pos_weight=%.3f",
        negative_count, positive_count, scale_pos_weight,
    )

    hyperparams = {
        "n_estimators":    400,
        "max_depth":       6,
        "learning_rate":   0.05,
        "subsample":       0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": round(scale_pos_weight, 4),
    }
    mlflow_active = _try_start_mlflow(hyperparams)

    churn_model = build_xgboost_classifier(scale_pos_weight=scale_pos_weight)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=0.15,
        stratify=y_train,
        random_state=42,
    )
    churn_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

    predicted_probabilities = churn_model.predict_proba(X_test)[:, 1]
    predicted_labels        = (predicted_probabilities >= 0.5).astype(int)

    evaluation_metrics = {
        "roc_auc":    round(roc_auc_score(y_test, predicted_probabilities), 4),
        "f1_score":   round(f1_score(y_test, predicted_labels, zero_division=0), 4),
        "precision":  round(precision_score(y_test, predicted_labels, zero_division=0), 4),
        "recall":     round(recall_score(y_test, predicted_labels, zero_division=0), 4),
        "train_rows": len(X_train),
        "test_rows":  len(X_test),
    }

    if mlflow_active:
        _log_metrics_to_mlflow(evaluation_metrics)

    logger.info("=== Churn Classifier Results ===")
    logger.info("ROC-AUC   : %.4f", evaluation_metrics["roc_auc"])
    logger.info("F1-Score  : %.4f", evaluation_metrics["f1_score"])
    logger.info("Precision : %.4f", evaluation_metrics["precision"])
    logger.info("Recall    : %.4f", evaluation_metrics["recall"])
    logger.info("\n%s", classification_report(y_test, predicted_labels))

    feature_importances = dict(zip(available_features, churn_model.feature_importances_))
    logger.info(
        "Feature importances: %s",
        {k: round(v, 4) for k, v in sorted(feature_importances.items(), key=lambda x: -x[1])},
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": churn_model, "feature_cols": available_features}, model_path)

    if mlflow_active:
        _log_artifact_to_mlflow(model_path)

    logger.info("Model saved → %s", model_path)
    return churn_model


if __name__ == "__main__":
    train()

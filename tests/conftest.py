"""Shared pytest fixtures and marker registration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR, OUTPUTS_DIR
from src.data_preprocessing import build_calendar_frame
from src.feature_engineering import build_feature_matrix_over_dates
from src.forecasting import MLDemandForecaster


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: tests requiring pre-trained models/*.joblib or outputs/*.csv artifacts",
    )


@pytest.fixture
def require_model_artifacts() -> None:
    """Fail with an actionable command if trained model artifacts are absent."""
    required = [
        "ml_forecaster.joblib",
        "rf_forecaster.joblib",
        "classical_forecaster.joblib",
        "seasonal_naive.joblib",
        "uncertainty_stats.json",
        "ml_background_sample.csv",
        "global_feature_importance.csv",
        "training_metadata.json",
    ]
    missing = [name for name in required if not (MODELS_DIR / name).exists()]
    if missing:
        pytest.fail(
            f"Missing trained model artifact(s) in {MODELS_DIR}: {missing}. "
            "Run `python -m src.train` first."
        )


@pytest.fixture
def require_evaluation_outputs() -> None:
    """Fail with an actionable command if rolling evaluation CSV/JSON outputs are absent."""
    required = [
        "model_metrics.csv",
        "tuning_results.csv",
        "predictions.csv",
        "daily_predictions.csv",
        "error_by_hour.csv",
        "error_by_segment.csv",
        "baseline_comparison.csv",
        "evaluation_summary.json",
    ]
    missing = [name for name in required if not (OUTPUTS_DIR / name).exists()]
    if missing:
        pytest.fail(
            f"Missing evaluation output(s) in {OUTPUTS_DIR}: {missing}. "
            "Run `python -m src.train` and `python -m src.evaluation` first."
        )


@pytest.fixture(scope="session")
def synthetic_ml_bundle() -> tuple[MLDemandForecaster, pd.DataFrame, pd.DataFrame]:
    """Deterministic in-memory ML model + feature matrix + background sample (no disk artifacts)."""
    ts = pd.date_range("2012-09-01 00:00:00", periods=45 * 24, freq="h")
    hourly = build_calendar_frame(ts)
    hr = hourly["hr"].to_numpy(dtype=float)
    wknd = hourly["is_weekend"].to_numpy(dtype=float)
    cnt = np.clip(
        60.0
        + 120.0 * np.exp(-0.5 * ((hr - 8.0) / 2.2) ** 2) * (1.0 - 0.5 * wknd)
        + 150.0 * np.exp(-0.5 * ((hr - 17.5) / 2.5) ** 2)
        + 40.0 * wknd,
        0.0,
        None,
    )
    hourly["cnt"] = cnt
    hourly["cnt_observed"] = cnt
    hourly["is_observed"] = True

    train_dates = list(pd.date_range("2012-09-20", periods=16, freq="D"))
    val_dates = list(pd.date_range("2012-10-06", periods=6, freq="D"))
    train_matrix = build_feature_matrix_over_dates(hourly, train_dates, observed_only=True)
    val_matrix = build_feature_matrix_over_dates(hourly, val_dates, observed_only=True)

    model = MLDemandForecaster(
        estimator_type="HistGradientBoostingRegressor",
        params={"max_iter": 30, "max_depth": 4, "learning_rate": 0.1, "min_samples_leaf": 5},
        random_state=42,
    ).fit_matrix(train_matrix)

    bg_df = train_matrix.sample(n=min(30, len(train_matrix)), random_state=42).reset_index(drop=True)
    return model, val_matrix.reset_index(drop=True), bg_df

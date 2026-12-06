"""Adversarial leakage detection and validation/test separation tests."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ACTIVE_MODEL_KEYS, MODELS_DIR
from src.data_preprocessing import extract_observed_holidays, load_raw_data, preprocess_hourly_data
from src.feature_engineering import FEATURE_COLUMNS, build_forecast_features
from src.forecasting import generate_24h_forecast


@pytest.mark.integration
def test_target_day_actual_change_cannot_alter_same_origin_forecasts(
    require_model_artifacts,
) -> None:
    """Changing target-day & future actual rental counts must leave all 24h predictions identical."""
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holidays = extract_observed_holidays(raw_df)

    origin = pd.Timestamp("2012-12-12")
    clean_history = hourly_df.loc[hourly_df["timestamp"] < origin].copy()

    # Adversarial poisoning of target day and all future rows
    poisoned_df = hourly_df.copy()
    future_mask = poisoned_df["timestamp"] >= origin
    poisoned_df.loc[future_mask, "cnt"] = 999999.0
    poisoned_df.loc[future_mask, "casual"] = 500000.0
    poisoned_df.loc[future_mask, "registered"] = 499999.0

    # 1. Feature matrix invariance
    f_clean = build_forecast_features(clean_history, origin, holiday_dates=holidays)
    f_poison = build_forecast_features(poisoned_df, origin, holiday_dates=holidays)
    assert np.allclose(
        f_clean[list(FEATURE_COLUMNS)].to_numpy(),
        f_poison[list(FEATURE_COLUMNS)].to_numpy(),
    )

    # 2. All four forecasting models invariance
    model_files = {
        "ml_hgb": "ml_forecaster.joblib",
        "ml_rf": "rf_forecaster.joblib",
        "classical_sar": "classical_forecaster.joblib",
        "seasonal_naive": "seasonal_naive.joblib",
    }
    for m_key in ACTIVE_MODEL_KEYS:
        m_obj = joblib.load(MODELS_DIR / model_files[m_key])
        res_clean = generate_24h_forecast(clean_history, origin, m_key, m_obj, holidays)
        res_poison = generate_24h_forecast(poisoned_df, origin, m_key, m_obj, holidays)
        assert np.allclose(
            res_clean.forecast_df["predicted_cnt"].to_numpy(),
            res_poison.forecast_df["predicted_cnt"].to_numpy(),
        ), f"Leakage detected in model {m_key}!"


@pytest.mark.integration
def test_validation_test_chronological_separation(
    require_model_artifacts,
) -> None:
    meta = json.loads((MODELS_DIR / "training_metadata.json").read_text(encoding="utf-8"))
    splits = meta["splits"]
    assert pd.Timestamp(splits["train_end"]) < pd.Timestamp(splits["val_start"])
    assert pd.Timestamp(splits["val_end"]) < pd.Timestamp(splits["test_start"])
    assert splits["val_days"] == 28
    assert splits["test_days"] == 28

"""Tests for Shapley additive XAI, peak ranking, fidelity, uncertainty, and recommendations."""

from __future__ import annotations

import json
import math

import joblib
import pandas as pd
import pytest

from src.config import ACTIVE_MODEL_KEYS, MODELS_DIR
from src.data_preprocessing import extract_observed_holidays, load_raw_data, preprocess_hourly_data
from src.explainability import (
    assess_uncertainty_and_conditions,
    explain_daily_demand,
    explain_model_prediction,
    extract_top_peak_hours,
    validate_explanation_fidelity,
)
from src.forecasting import generate_24h_forecast
from src.recommendations import generate_operator_recommendations


@pytest.mark.integration
def test_explanations_reconciliation_peaks_uncertainty_and_recommendations(
    require_model_artifacts,
) -> None:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holidays = extract_observed_holidays(raw_df)
    uncertainty_stats = json.loads((MODELS_DIR / "uncertainty_stats.json").read_text(encoding="utf-8"))
    background_df = pd.read_csv(MODELS_DIR / "ml_background_sample.csv")
    global_imp_df = pd.read_csv(MODELS_DIR / "global_feature_importance.csv")

    assert set(global_imp_df["model_key"]) == {"ml_hgb", "ml_rf"}

    models = {
        "ml_hgb": joblib.load(MODELS_DIR / "ml_forecaster.joblib"),
        "ml_rf": joblib.load(MODELS_DIR / "rf_forecaster.joblib"),
        "classical_sar": joblib.load(MODELS_DIR / "classical_forecaster.joblib"),
        "seasonal_naive": joblib.load(MODELS_DIR / "seasonal_naive.joblib"),
    }

    origin = pd.Timestamp("2012-12-25")  # Christmas Day (rare holiday in test set)
    avail = hourly_df.loc[hourly_df["timestamp"] < origin]
    actual_day = hourly_df.loc[hourly_df["date"] == origin]

    method_names = set()
    for m_key in ACTIVE_MODEL_KEYS:
        m_obj = models[m_key]
        res = generate_24h_forecast(avail, origin, m_key, m_obj, holidays)
        u_info = assess_uncertainty_and_conditions(res, avail, uncertainty_stats)
        res.forecast_df = u_info["forecast_with_intervals_df"]

        # Uncertainty bounds & widths must be valid
        assert u_info["daily_low"] <= u_info["daily_high"]
        assert u_info["daily_interval_width"] >= 0.0
        assert u_info["mean_hourly_width"] >= 0.0
        assert u_info["has_warnings"]
        assert any("Holiday" in w["type"] for w in u_info["ood_warnings"])

        daily = explain_daily_demand(res, avail, actual_day)
        assert daily["actual_total"] is not None

        # Verify top-3 peak hour descending order
        peaks = extract_top_peak_hours(res, avail, model_obj=m_obj, background_df=background_df)
        assert len(peaks) == 3
        assert peaks[0]["predicted_cnt"] >= peaks[1]["predicted_cnt"] >= peaks[2]["predicted_cnt"]

        # Inspect non-peak hour (e.g., 08:00) and verify additive reconciliation for ML & Classical
        exp = explain_model_prediction(
            res, avail, model_obj=m_obj, background_df=background_df, target_hour=8
        )
        assert exp["model_key"] == m_key
        assert exp["target_hour"] == 8
        method_names.add(exp["method_name"])
        if m_key in ("ml_hgb", "ml_rf"):
            recon = exp["reconciliation"]
            assert recon is not None
            assert recon["reconciliation_error"] < 0.05
            assert math.isclose(
                recon["baseline_expected"] + recon["sum_contributions"],
                recon["predicted_value"],
                abs_tol=0.1,
            )

        fidelity = validate_explanation_fidelity(res, avail, model_obj=m_obj, holiday_dates=holidays)
        assert fidelity.passed, f"Fidelity failed for {m_key}: {fidelity.summary}"

        recs = generate_operator_recommendations(res, daily, peaks, u_info)
        assert len(recs) >= 4
        combined_text = " ".join(r["recommendation"].lower() for r in recs)
        assert "station #" not in combined_text
        assert any("maintenance" in r["category"].lower() for r in recs)

    assert len(method_names) == 3  # ML Shapley, Classical SAR, Seasonal Naive

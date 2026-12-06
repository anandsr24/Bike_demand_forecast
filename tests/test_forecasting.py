"""Tests for 4 forecasting models, rolling evaluation, interval coverage, what-if, CSV, and UI."""

from __future__ import annotations

import datetime as dt
import math

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ACTIVE_MODEL_KEYS, MODELS_DIR, OUTPUTS_DIR
from src.data_preprocessing import extract_observed_holidays, load_raw_data, preprocess_hourly_data
from src.forecasting import (
    SeasonalNaiveForecaster,
    generate_24h_forecast,
    simulate_what_if_forecast,
)


def _load_all_models() -> dict[str, object]:
    return {
        "ml_hgb": joblib.load(MODELS_DIR / "ml_forecaster.joblib"),
        "ml_rf": joblib.load(MODELS_DIR / "rf_forecaster.joblib"),
        "classical_sar": joblib.load(MODELS_DIR / "classical_forecaster.joblib"),
        "seasonal_naive": joblib.load(MODELS_DIR / "seasonal_naive.joblib"),
    }


@pytest.mark.integration
def test_all_four_models_24h_non_negative_and_daily_total(
    require_model_artifacts,
) -> None:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holidays = extract_observed_holidays(raw_df)
    origin = pd.Timestamp("2013-01-01")
    models = _load_all_models()

    for m_key in ACTIVE_MODEL_KEYS:
        res = generate_24h_forecast(hourly_df, origin, m_key, models[m_key], holidays)
        df_out = res.forecast_df
        assert len(df_out) == 24
        assert list(df_out["hr"]) == list(range(24))
        assert df_out["timestamp"].is_monotonic_increasing
        assert (df_out["predicted_cnt"] >= 0.0).all()
        assert math.isclose(res.total_predicted, float(df_out["predicted_cnt"].sum()), rel_tol=1e-9)
        assert res.total_predicted > 0.0


def test_seasonal_naive_fallback_when_prev_week_missing() -> None:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holidays = extract_observed_holidays(raw_df)

    # 2012-11-05 is 7 days after Hurricane Sandy (2012-10-29 had missing hours)
    origin = pd.Timestamp("2012-11-05")
    naive = SeasonalNaiveForecaster()
    res = generate_24h_forecast(hourly_df, origin, "seasonal_naive", naive, holidays)
    assert len(res.forecast_df) == 24
    assert res.forecast_df["naive_source_reason"].str.contains("Fallback").any()


@pytest.mark.integration
def test_what_if_simulator_does_not_mutate_history(
    require_model_artifacts,
) -> None:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holidays = extract_observed_holidays(raw_df)
    origin = pd.Timestamp("2013-01-01")
    models = _load_all_models()

    before_sum = float(hourly_df["cnt"].sum())
    base = generate_24h_forecast(hourly_df, origin, "ml_hgb", models["ml_hgb"], holidays)
    scen = simulate_what_if_forecast(
        hourly_df,
        origin,
        "ml_hgb",
        models["ml_hgb"],
        holiday_dates=holidays,
        holiday_override=False,
        day_type_override="Force Weekday",
        recent_demand_scale_pct=20.0,
    )
    after_sum = float(hourly_df["cnt"].sum())
    assert before_sum == after_sum
    assert len(scen.forecast_df) == 24
    assert scen.total_predicted != base.total_predicted


@pytest.mark.integration
def test_rolling_evaluation_artifacts_and_coverage_math(
    require_model_artifacts,
    require_evaluation_outputs,
) -> None:
    import json
    import numpy as np
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    metrics_df = pd.read_csv(OUTPUTS_DIR / "model_metrics.csv")
    tuning_df = pd.read_csv(OUTPUTS_DIR / "tuning_results.csv")
    preds_df = pd.read_csv(OUTPUTS_DIR / "predictions.csv")
    daily_df = pd.read_csv(OUTPUTS_DIR / "daily_predictions.csv")
    hr_err_df = pd.read_csv(OUTPUTS_DIR / "error_by_hour.csv")
    seg_err_df = pd.read_csv(OUTPUTS_DIR / "error_by_segment.csv")
    bench_df = pd.read_csv(OUTPUTS_DIR / "baseline_comparison.csv")
    u_stats = json.loads((MODELS_DIR / "uncertainty_stats.json").read_text(encoding="utf-8"))

    assert set(metrics_df["model_key"]) == set(ACTIVE_MODEL_KEYS)
    assert int(metrics_df["is_best_model"].sum()) == 1
    # Best model must be chosen exclusively via lowest chronological validation RMSE
    best_by_val = str(metrics_df.loc[metrics_df["val_rmse"].idxmin(), "model_key"])
    best_flagged = str(metrics_df.loc[metrics_df["is_best_model"], "model_key"].iloc[0])
    assert best_by_val == best_flagged

    assert len(tuning_df) >= 10
    assert len(preds_df) == 28 * 24 * 4
    assert len(daily_df) == 28 * 4
    assert "matched_predicted_daily_cnt" in daily_df.columns
    assert len(hr_err_df) == 24 * 4
    assert not seg_err_df.empty
    assert "simple_28d_hour_avg" in set(bench_df["model_key"])

    # Verify all 4 models evaluated on the exact same 670 observed timestamps
    # and the 2 missing slots in 672-slot grid are 2012-12-24 04:00 & 2012-12-25 03:00
    obs_sets = {}
    for m_key in ACTIVE_MODEL_KEYS:
        m_all = preds_df.loc[preds_df["model_key"] == m_key]
        missing = m_all.loc[~m_all["is_observed"].fillna(False), ["dteday", "hr"]]
        missing_pairs = set(zip(missing["dteday"], missing["hr"].astype(int)))
        assert missing_pairs == {("2012-12-24", 4), ("2012-12-25", 3)}
        obs_sets[m_key] = set(m_all.loc[m_all["is_observed"].fillna(False), "timestamp"])
    ref_set = obs_sets[ACTIVE_MODEL_KEYS[0]]
    assert len(ref_set) == 670
    assert all(s == ref_set for s in obs_sets.values())

    # Verify MAE, RMSE, WAPE, hourly & daily interval coverage directly from saved predictions
    for _, row in metrics_df.iterrows():
        mk = row["model_key"]
        assert u_stats["models"][mk]["val_days_count"] == 28
        sub = preds_df.loc[(preds_df["model_key"] == mk) & (preds_df["is_observed"].fillna(False))]
        yt = sub["actual_cnt"].to_numpy(dtype=float)
        yp = sub["predicted_cnt"].to_numpy(dtype=float)
        assert abs(round(float(mean_absolute_error(yt, yp)), 2) - float(row["mae"])) < 1e-6
        assert abs(round(float(root_mean_squared_error(yt, yp)), 2) - float(row["rmse"])) < 1e-6
        wape = float(np.sum(np.abs(yt - yp)) / np.sum(np.abs(yt)))
        assert abs(round(wape, 4) - float(row["wape"])) < 1e-6

        calc_cov = float(
            ((sub["actual_cnt"] >= sub["interval_low"]) & (sub["actual_cnt"] <= sub["interval_high"])).mean()
        )
        assert abs(round(calc_cov, 4) - float(row["test_empirical_80pct_coverage"])) < 1e-6
        d_sub = daily_df.loc[daily_df["model_key"] == mk]
        assert abs(round(float(d_sub["in_daily_band"].mean()), 4) - float(row["test_daily_80pct_coverage"])) < 1e-6


@pytest.mark.integration
def test_streamlit_app_model_and_date_switching_and_csv_export(
    require_model_artifacts,
    require_evaluation_outputs,
) -> None:
    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert len(at.tabs) == 6
    assert len(at.get("download_button")) >= 1

    # Switch model across all 4 model families
    for m_key in ("ml_rf", "classical_sar", "seasonal_naive", "ml_hgb"):
        at.sidebar.selectbox[0].select(m_key).run()
        assert not at.exception

    # Switch date into historical 28-day backtesting window (Christmas Day 2012-12-25)
    at.sidebar.date_input[0].set_value(dt.date(2012, 12, 25)).run()
    assert not at.exception

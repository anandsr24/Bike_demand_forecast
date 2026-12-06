"""Tests for missing-observation handling, genuine zeros, matched daily coverage, and selection wording."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ACTIVE_MODEL_KEYS, MODELS_DIR, OUTPUTS_DIR
from src.data_preprocessing import (
    build_calendar_frame,
    extract_observed_holidays,
    load_raw_data,
    preprocess_hourly_data,
)
from src.evaluation import (
    _compute_simple_28d_hour_baseline,
    evaluate_daily_interval_coverage,
)
from src.feature_engineering import FEATURE_COLUMNS, build_forecast_features
from src.forecasting import (
    ClassicalSeasonalARForecaster,
    SeasonalNaiveForecaster,
    generate_24h_forecast,
    simulate_what_if_forecast,
)


def _make_synthetic_history(days: int = 20) -> pd.DataFrame:
    ts = pd.date_range("2012-10-01 00:00:00", periods=days * 24, freq="h")
    df = build_calendar_frame(ts)
    # Deterministic non-zero synthetic counts (50..150)
    df["cnt_observed"] = 50.0 + (df["hr"].astype(float) * 4.0)
    df["cnt"] = df["cnt_observed"]
    df["is_observed"] = True
    return df


def test_preprocess_preserves_genuine_zeros_and_keeps_missing_nan() -> None:
    raw = load_raw_data()
    # Inject a genuine zero-demand observation at an existing row on a copy
    raw_mod = raw.copy()
    raw_mod.loc[0, "cnt"] = 0
    hourly = preprocess_hourly_data(raw_mod)

    # First row is genuinely observed with cnt == 0.0
    assert bool(hourly.loc[0, "is_observed"]) is True
    assert float(hourly.loc[0, "cnt"]) == 0.0
    assert float(hourly.loc[0, "cnt_observed"]) == 0.0

    # Unobserved slots (e.g. 2012-12-24 04:00) must remain NaN, NOT 0.0
    miss = hourly.loc[(hourly["dteday"] == "2012-12-24") & (hourly["hr"] == 4)].iloc[0]
    assert bool(miss["is_observed"]) is False
    assert np.isnan(miss["cnt"])
    assert np.isnan(miss["cnt_observed"])


def test_genuine_zero_preserved_while_missing_lags_and_windows_use_observed_fallbacks() -> None:
    df = _make_synthetic_history(days=20)
    origin = pd.Timestamp("2012-10-20 00:00:00")

    # 1. Genuine zero at t - 24h for hr=6 (2012-10-19 06:00) MUST be preserved as lag_24h == 0.0
    genuine_zero_ts = pd.Timestamp("2012-10-19 06:00:00")
    df.loc[df["timestamp"] == genuine_zero_ts, ["cnt", "cnt_observed"]] = 0.0

    # 2. Missing timestamp at t - 24h for hr=8 (2012-10-19 08:00) MUST NOT become 0.0
    miss_24_ts = pd.Timestamp("2012-10-19 08:00:00")
    df.loc[df["timestamp"] == miss_24_ts, ["cnt", "cnt_observed"]] = np.nan
    df.loc[df["timestamp"] == miss_24_ts, "is_observed"] = False

    # 3. Missing timestamp at t - 168h for hr=10 (2012-10-13 10:00) MUST NOT become 0.0
    miss_168_ts = pd.Timestamp("2012-10-13 10:00:00")
    df.loc[df["timestamp"] == miss_168_ts, ["cnt", "cnt_observed"]] = np.nan
    df.loc[df["timestamp"] == miss_168_ts, "is_observed"] = False

    # 4. Missing observations inside last 24h rolling window (2012-10-19 01:00 and 02:00)
    for miss_ts in (pd.Timestamp("2012-10-19 01:00:00"), pd.Timestamp("2012-10-19 02:00:00")):
        df.loc[df["timestamp"] == miss_ts, ["cnt", "cnt_observed"]] = np.nan
        df.loc[df["timestamp"] == miss_ts, "is_observed"] = False

    feats = build_forecast_features(df, origin)

    # Genuine zero preserved as exact lag_24h == 0.0
    assert float(feats.loc[feats["hr"] == 6, "lag_24h"].iloc[0]) == 0.0

    # Missing 24h lag at hr=8 fell back to observed same-hour 7d mean (50 + 8*4 = 82.0), NOT 0.0
    assert float(feats.loc[feats["hr"] == 8, "lag_24h"].iloc[0]) == pytest.approx(82.0)

    # Missing 168h lag at hr=10 fell back to observed same-hour daytype mean (50 + 10*4 = 90.0), NOT 0.0
    assert float(feats.loc[feats["hr"] == 10, "lag_168h"].iloc[0]) == pytest.approx(90.0)

    # Rolling origin_last_24h_mean computed strictly over observed rows (matching manual observed mean)
    obs_last_24 = df.loc[
        (df["timestamp"] >= origin - pd.Timedelta(hours=24))
        & (df["timestamp"] < origin)
        & (df["is_observed"])
    ]
    assert float(feats["origin_last_24h_mean"].iloc[0]) == pytest.approx(float(obs_last_24["cnt"].mean()))


def test_adding_future_target_day_actuals_does_not_change_earlier_origin_features() -> None:
    raw = load_raw_data()
    hourly = preprocess_hourly_data(raw)
    holidays = extract_observed_holidays(raw)

    origin = pd.Timestamp("2012-12-20 00:00:00")
    # History truncated strictly before origin (no future records)
    before_only = hourly.loc[hourly["timestamp"] < origin].copy()
    feats_before = build_forecast_features(before_only, origin, holiday_dates=holidays)

    # Now append/modify future target-day and subsequent-day actuals
    with_future = hourly.copy()
    future_mask = with_future["timestamp"] >= origin
    with_future.loc[future_mask, "cnt"] = 12345.0
    with_future.loc[future_mask, "cnt_observed"] = 12345.0
    with_future.loc[future_mask, "is_observed"] = True
    feats_with_future = build_forecast_features(with_future, origin, holiday_dates=holidays)

    assert np.allclose(
        feats_before[list(FEATURE_COLUMNS)].to_numpy(),
        feats_with_future[list(FEATURE_COLUMNS)].to_numpy(),
    )


@pytest.mark.integration
def test_consistent_missing_data_treatment_across_all_models_and_what_if(
    require_model_artifacts,
) -> None:
    raw = load_raw_data()
    hourly = preprocess_hourly_data(raw)
    holidays = extract_observed_holidays(raw)
    # 2012-12-25 follows 2012-12-24 which has missing hour 04:00 (lag_24h missing!)
    origin = pd.Timestamp("2012-12-25 00:00:00")

    # Corrupting unobserved slots' raw `cnt` values must have ZERO effect on ANY model or benchmark
    hourly_corrupted_unobs = hourly.copy()
    unobs_mask = ~hourly_corrupted_unobs["is_observed"]
    hourly_corrupted_unobs.loc[unobs_mask, "cnt"] = 88888.0

    model_files = {
        "ml_hgb": "ml_forecaster.joblib",
        "ml_rf": "rf_forecaster.joblib",
        "classical_sar": "classical_forecaster.joblib",
        "seasonal_naive": "seasonal_naive.joblib",
    }
    for m_key in ACTIVE_MODEL_KEYS:
        m_obj = joblib.load(MODELS_DIR / model_files[m_key])
        r1 = generate_24h_forecast(hourly, origin, m_key, m_obj, holidays)
        r2 = generate_24h_forecast(hourly_corrupted_unobs, origin, m_key, m_obj, holidays)
        assert np.allclose(
            r1.forecast_df["predicted_cnt"].to_numpy(),
            r2.forecast_df["predicted_cnt"].to_numpy(),
        ), f"Unobserved cnt leaked into model {m_key}!"

    # Simple 28-day hourly benchmark must also ignore unobserved slots
    b1 = _compute_simple_28d_hour_baseline(hourly, (origin,))
    b2 = _compute_simple_28d_hour_baseline(hourly_corrupted_unobs, (origin,))
    assert b1["mae"] == b2["mae"] and b1["rmse"] == b2["rmse"]

    # Classical SAR fit must handle NaNs on unobserved slots without producing NaN weights
    sar = ClassicalSeasonalARForecaster().fit(hourly.loc[hourly["date"] <= pd.Timestamp("2012-11-05")])
    assert np.all(np.isfinite(sar.ar_model.coef_))

    # Seasonal Naive must never report grid-imputed unobserved slots
    naive_res = generate_24h_forecast(hourly, pd.Timestamp("2012-11-05"), "seasonal_naive", SeasonalNaiveForecaster(), holidays)
    assert not naive_res.forecast_df["naive_source_reason"].str.contains("grid-imputed").any()

    # What-if simulator must not mutate original history and must obey unobserved mask
    snap = hourly.copy(deep=True)
    m_hgb = joblib.load(MODELS_DIR / "ml_forecaster.joblib")
    s1 = simulate_what_if_forecast(hourly, origin, "ml_hgb", m_hgb, holidays, recent_demand_scale_pct=20.0)
    s2 = simulate_what_if_forecast(hourly_corrupted_unobs, origin, "ml_hgb", m_hgb, holidays, recent_demand_scale_pct=20.0)
    assert np.allclose(s1.forecast_df["predicted_cnt"].to_numpy(), s2.forecast_df["predicted_cnt"].to_numpy())
    pd.testing.assert_frame_equal(hourly, snap)


@pytest.mark.integration
def test_daily_interval_coverage_incomplete_days_and_validation_selection_wording(
    require_evaluation_outputs,
) -> None:
    daily_df = pd.read_csv(OUTPUTS_DIR / "daily_predictions.csv")
    metrics_df = pd.read_csv(OUTPUTS_DIR / "model_metrics.csv")
    summary = json.loads((OUTPUTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))

    # Verify matched observed-hour columns exist and differ from full 24h on incomplete days
    assert {
        "predicted_daily_cnt",
        "matched_predicted_daily_cnt",
        "matched_daily_interval_low",
        "matched_daily_interval_high",
        "in_daily_band",
    }.issubset(daily_df.columns)

    incomplete = daily_df.loc[daily_df["observed_hours"] < 24]
    assert not incomplete.empty
    # Check in_daily_band uses matched_daily_interval_low/high
    expected_band = (
        daily_df["actual_daily_cnt"] >= daily_df["matched_daily_interval_low"]
    ) & (daily_df["actual_daily_cnt"] <= daily_df["matched_daily_interval_high"])
    assert (daily_df["in_daily_band"] == expected_band).all()

    # Verify model selection wording and validation-RMSE exclusivity
    assert (
        summary["selection_rationale"]
        == "Selected based on the lowest chronological validation RMSE. Final test metrics are reported separately and were not used for model selection."
    )
    best_by_val = str(metrics_df.loc[metrics_df["val_rmse"].idxmin(), "model_key"])
    assert summary["best_model_key"] == best_by_val


def test_missing_observations_consecutive_entire_day_and_window_boundaries() -> None:
    df = _make_synthetic_history(days=20)
    origin = pd.Timestamp("2012-10-20 00:00:00")

    # 1. Consecutive missing block: 6 hours (06:00..11:00) on 2012-10-19 + corrupt their raw cnt
    consec_ts = [pd.Timestamp(f"2012-10-19 {h:02d}:00:00") for h in range(6, 12)]
    df.loc[df["timestamp"].isin(consec_ts), ["cnt", "cnt_observed"]] = 99999.0
    df.loc[df["timestamp"].isin(consec_ts), "is_observed"] = False

    # 2. Missing at exact rolling-window boundaries: start of 24h (2012-10-19 00:00),
    # end of 24h (2012-10-19 23:00), and start of 7d same-hour (2012-10-13 03:00)
    boundary_ts = [
        pd.Timestamp("2012-10-19 00:00:00"),
        pd.Timestamp("2012-10-19 23:00:00"),
        pd.Timestamp("2012-10-13 03:00:00"),
    ]
    df.loc[df["timestamp"].isin(boundary_ts), ["cnt", "cnt_observed"]] = 77777.0
    df.loc[df["timestamp"].isin(boundary_ts), "is_observed"] = False

    feats = build_forecast_features(df, origin)
    assert not feats[list(FEATURE_COLUMNS)].isna().any().any()

    # Exact 24h observed window check (strictly observed rows only, invariant to 77777/99999)
    obs_24h = df.loc[
        (df["timestamp"] >= origin - pd.Timedelta(hours=24))
        & (df["timestamp"] < origin)
        & (df["is_observed"])
    ]
    assert len(obs_24h) == 16
    assert float(feats["origin_last_24h_mean"].iloc[0]) == pytest.approx(float(obs_24h["cnt"].mean()))

    # Origin last 3h window: 23:00 is unobserved -> only 21:00 and 22:00 observed
    obs_3h = df.loc[
        (df["timestamp"] >= origin - pd.Timedelta(hours=3))
        & (df["timestamp"] < origin)
        & (df["is_observed"])
    ]
    assert len(obs_3h) == 2
    assert float(feats["origin_last_3h_mean"].iloc[0]) == pytest.approx(float(obs_3h["cnt"].mean()))

    # 3. Entirely missing prior day (all 24h of 2012-10-19 unobserved):
    # Must fall back cleanly to earlier observed history (> 0), never NaN or artificial 0.0
    df_blank_day = _make_synthetic_history(days=20)
    blank_mask = df_blank_day["dteday"] == "2012-10-19"
    df_blank_day.loc[blank_mask, ["cnt", "cnt_observed"]] = np.nan
    df_blank_day.loc[blank_mask, "is_observed"] = False
    # Also make last 7 days missing for origin_last_24h fallback verification -> uses global observed mean
    feats_blank = build_forecast_features(df_blank_day, origin)
    assert not feats_blank[list(FEATURE_COLUMNS)].isna().any().any()
    assert (feats_blank["lag_24h"] > 0.0).all()
    assert (feats_blank["origin_last_24h_mean"] > 0.0).all()
    assert (feats_blank["origin_last_3h_mean"] > 0.0).all()

    # Classical SAR and Seasonal Naive must handle blank prior day cleanly
    naive_res = generate_24h_forecast(df_blank_day, origin, "seasonal_naive", SeasonalNaiveForecaster())
    assert len(naive_res.forecast_df) == 24
    assert (naive_res.forecast_df["predicted_cnt"] > 0.0).all()
    sar = ClassicalSeasonalARForecaster().fit(df_blank_day.loc[df_blank_day["timestamp"] < origin])
    sar_res = generate_24h_forecast(df_blank_day, origin, "classical_sar", sar)
    assert len(sar_res.forecast_df) == 24
    assert np.all(np.isfinite(sar_res.forecast_df["predicted_cnt"].to_numpy()))


def test_daily_interval_coverage_synthetic_scenarios() -> None:
    rows = []
    # Day 1: 24 observed hours, pred=100/hr (2400), actual=101/hr (2424) -> inside +-50
    # Day 2: 23 observed hours (1 missing), full 24h pred=2400, matched 23h pred=2300,
    #        actual over 23 observed hrs=2310 -> inside matched [2250, 2350] (would fail naive [2350, 2450])
    # Day 3: 16 observed hours (8 missing), matched 16h pred=1600, actual=1720 -> outside [1550, 1650]
    # Day 4: 0 observed hours (all missing) -> excluded from denominator & mean width
    configs = [
        ("2012-12-01", set(), 101.0),
        ("2012-12-02", {4}, 2310.0 / 23.0),
        ("2012-12-03", set(range(8)), 1720.0 / 16.0),
        ("2012-12-04", set(range(24)), np.nan),
    ]
    for dteday, missing_hrs, actual_val in configs:
        for hr in range(24):
            obs = hr not in missing_hrs
            rows.append(
                {
                    "dteday": dteday,
                    "hr": hr,
                    "predicted_cnt": 100.0,
                    "actual_cnt": actual_val if obs else np.nan,
                    "is_observed": obs,
                    "is_weekend": 0,
                    "holiday": 0,
                }
            )
    preds_df = pd.DataFrame(rows)

    daily_agg, cov_all, cov_complete, mean_width = evaluate_daily_interval_coverage(
        preds_df, daily_q10=-50.0, daily_q90=50.0, model_key="test", model_name="Test"
    )
    assert len(daily_agg) == 4
    assert mean_width == pytest.approx(100.0)

    d1 = daily_agg.loc[daily_agg["dteday"] == "2012-12-01"].iloc[0]
    d2 = daily_agg.loc[daily_agg["dteday"] == "2012-12-02"].iloc[0]
    d3 = daily_agg.loc[daily_agg["dteday"] == "2012-12-03"].iloc[0]
    d4 = daily_agg.loc[daily_agg["dteday"] == "2012-12-04"].iloc[0]

    assert int(d1["observed_hours"]) == 24 and bool(d1["in_daily_band"]) is True
    assert int(d2["observed_hours"]) == 23
    assert float(d2["predicted_daily_cnt"]) == pytest.approx(2400.0)
    assert float(d2["matched_predicted_daily_cnt"]) == pytest.approx(2300.0)
    assert bool(d2["in_daily_band"]) is True
    assert int(d3["observed_hours"]) == 16
    assert float(d3["matched_predicted_daily_cnt"]) == pytest.approx(1600.0)
    assert bool(d3["in_daily_band"]) is False
    assert int(d4["observed_hours"]) == 0
    assert pd.isna(d4["in_daily_band"])

    # 2 covered days out of 3 evaluable days (Day 4 with 0 observed hours excluded!)
    assert cov_all == pytest.approx(2.0 / 3.0)
    # 1 complete 24h day covered out of 1
    assert cov_complete == pytest.approx(1.0)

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
    import numpy as np
    from app import _build_hourly_demand_chart
    from src.data_preprocessing import load_raw_data, preprocess_hourly_data

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert [t.label for t in at.tabs] == ["Forecast & Daily Plan", "Model Performance & Validation"]
    assert at.date_input[0].value == dt.date(2012, 12, 28)
    assert list(at.selectbox[0].options) == [
        "HistGradientBoosting (ML) — Recommended",
        "Seasonal Naive — Previous Week Baseline",
    ]
    assert len(at.get("download_button")) >= 1

    hgb_total_text = at.metric[0].value

    # Switch to Seasonal Naive — explanation updates & Day-type override is disabled
    at.selectbox[0].select("seasonal_naive").run()
    assert not at.exception
    naive_total_text = at.metric[0].value
    assert naive_total_text != hgb_total_text
    assert any("Seasonal Naive bases all 24 hours" in m.value for m in at.markdown)
    assert at.selectbox[2].disabled is True

    # Switch back to HistGradientBoosting, test What-If slider updates immediately on same rerun & resets immediately
    at.selectbox[0].select("ml_hgb").run()
    assert not at.exception
    assert at.selectbox[2].disabled is False
    assert not any("Active What-If Scenario" in i.value for i in at.info)

    at.slider[0].set_value(15).run()
    assert not at.exception
    assert any("Active What-If Scenario" in i.value for i in at.info)

    # Reset via Reset button restores baseline immediately on the same rerun
    at.button[0].click().run()
    assert not at.exception
    assert not any("Active What-If Scenario" in i.value for i in at.info)

    at.date_input[0].set_value(dt.date(2012, 12, 24)).run()
    assert not at.exception

    # Verify missing actual hours stay NaN (not 0.0) in both hourly demand chart and CSV export data
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    actual_dec24 = hourly_df.loc[hourly_df["dteday"] == "2012-12-24"].sort_values("hr")
    dummy_pred = actual_dec24[["hr", "timestamp", "dteday", "is_weekend", "holiday", "workingday"]].copy()
    dummy_pred["predicted_cnt"] = 100.0
    dummy_pred["interval_low"] = 80.0
    dummy_pred["interval_high"] = 120.0
    fig = _build_hourly_demand_chart(dummy_pred, actual_dec24, "HistGradientBoosting (ML)")
    actual_trace = [tr for tr in fig.data if tr.name == "Actual Recorded Rentals"][0]
    assert np.isnan(actual_trace.y[4])
    assert actual_trace.connectgaps is False

    export_check = dummy_pred.merge(
        actual_dec24[["timestamp", "cnt_observed"]], on="timestamp", how="left"
    ).rename(columns={"cnt_observed": "actual_cnt"})
    assert np.isnan(export_check.loc[export_check["hr"] == 4, "actual_cnt"].iloc[0])

    # Verify predictions.csv preserves NaN for missing actuals (2012-12-24 04:00 & 2012-12-25 03:00)
    preds_csv = pd.read_csv(OUTPUTS_DIR / "predictions.csv")
    miss_rows = preds_csv.loc[~preds_csv["is_observed"].fillna(False), "actual_cnt"]
    assert miss_rows.isna().all()

    # Switch date into historical 28-day backtesting window (Christmas Day 2012-12-25)
    at.date_input[0].set_value(dt.date(2012, 12, 25)).run()
    assert not at.exception
    assert any("Holiday with Limited Historical Examples" in i.value for i in at.info)


def test_what_if_seasonal_naive_day_type_disabled_holiday_inference_and_24h_contract(
    synthetic_ml_bundle,
) -> None:
    import pytest
    from src.data_preprocessing import build_calendar_frame
    from src.forecasting import ClassicalSeasonalARForecaster

    ml_model, _, _ = synthetic_ml_bundle
    ts = pd.date_range("2012-11-25 00:00:00", periods=40 * 24, freq="h")
    hist = build_calendar_frame(ts)
    hist["cnt_observed"] = 80.0 + hist["hr"].astype(float) * 3.0
    hist["cnt"] = hist["cnt_observed"]
    hist["is_observed"] = True
    origin = pd.Timestamp("2013-01-01 00:00:00")

    # 1. Seasonal Naive must reject non-default day_type_override cleanly
    with pytest.raises(ValueError, match="day_type_override is unavailable for seasonal_naive"):
        simulate_what_if_forecast(
            hist,
            origin,
            "seasonal_naive",
            SeasonalNaiveForecaster(),
            day_type_override="Force Weekend",
        )

    # 2. holiday_dates=None must preserve inferred/extended US holidays (Christmas 2012-12-25 -> holiday==1)
    hist_snap = hist.copy(deep=True)
    res_inferred_hol = simulate_what_if_forecast(
        hist, origin, "ml_hgb", ml_model, holiday_dates=None
    )
    assert int(res_inferred_hol.forecast_df["holiday"].iloc[0]) == 1
    pd.testing.assert_frame_equal(hist, hist_snap)

    # 3. All synthetic models return 24 ordered, non-negative hourly predictions
    sar = ClassicalSeasonalARForecaster(seasonal_window_days=14, ar_order=6).fit(
        hist.loc[hist["timestamp"] < origin]
    )
    for key, obj in [
        ("ml_hgb", ml_model),
        ("seasonal_naive", SeasonalNaiveForecaster()),
        ("classical_sar", sar),
    ]:
        out = generate_24h_forecast(hist, origin, key, obj)
        assert len(out.forecast_df) == 24
        assert list(out.forecast_df["hr"]) == list(range(24))
        assert (out.forecast_df["predicted_cnt"] >= 0.0).all()

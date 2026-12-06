"""Rolling 24-hour forecast evaluation, segmented breakdowns, and baseline comparison."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import (
    ACTIVE_MODEL_KEYS,
    ARTIFACT_VERSION,
    MODEL_DISPLAY_NAMES,
    MODELS_DIR,
    OUTPUTS_DIR,
    TEST_DAYS,
    VAL_DAYS,
    get_logger,
)
from src.data_preprocessing import (
    extract_observed_holidays,
    get_chronological_splits,
    load_raw_data,
    preprocess_hourly_data,
)
from src.forecasting import generate_24h_forecast
from src.train import compute_wape

logger = get_logger("bikeshare_ai.evaluation")


def evaluate_daily_interval_coverage(
    model_preds: pd.DataFrame,
    daily_q10: float,
    daily_q90: float,
    model_key: str = "",
    model_name: str = "",
) -> tuple[pd.DataFrame, float, float, float]:
    """Aggregate hourly predictions to daily rows and compute matched observed-hour coverage.

    Keeps full 24-hour ``predicted_daily_cnt`` and display intervals intact, while
    evaluating ``in_daily_band`` strictly on ``matched_predicted_daily_cnt`` (the
    sum over observed hours only) so incomplete days never compare 24-hour predictions
    against partial actuals. Days with zero observed hours are excluded from coverage.
    """
    if model_preds.empty:
        return pd.DataFrame(), float("nan"), float("nan"), 0.0

    work = model_preds.copy()
    if "is_weekend" not in work.columns:
        work["is_weekend"] = 0
    if "holiday" not in work.columns:
        work["holiday"] = 0

    obs_mask = work["is_observed"].fillna(False).astype(bool)
    obs_df = work.loc[obs_mask].copy()
    if not obs_df.empty:
        obs_df["_obs_int"] = obs_df["is_observed"].astype(int)
        obs_daily_agg = (
            obs_df.groupby("dteday", as_index=False)
            .agg(
                matched_predicted_daily_cnt=("predicted_cnt", "sum"),
                actual_daily_cnt=("actual_cnt", "sum"),
                observed_hours=("_obs_int", "sum"),
            )
        )
    else:
        obs_daily_agg = pd.DataFrame(
            columns=["dteday", "matched_predicted_daily_cnt", "actual_daily_cnt", "observed_hours"]
        )

    daily_agg = (
        work.groupby("dteday", as_index=False)
        .agg(
            predicted_daily_cnt=("predicted_cnt", "sum"),
            is_weekend=("is_weekend", "first"),
            holiday=("holiday", "first"),
        )
        .merge(obs_daily_agg, on="dteday", how="left")
    )
    daily_agg["observed_hours"] = daily_agg["observed_hours"].fillna(0).astype(int)
    daily_agg["model_key"] = model_key
    daily_agg["model"] = model_name

    # Full 24h display interval
    daily_agg["daily_interval_low"] = np.clip(
        daily_agg["predicted_daily_cnt"] + float(daily_q10), 0.0, None
    )
    daily_agg["daily_interval_high"] = np.clip(
        daily_agg["predicted_daily_cnt"] + float(daily_q90), 0.0, None
    )
    # Matched observed-hour interval for honest coverage evaluation against actual_daily_cnt
    daily_agg["matched_daily_interval_low"] = np.clip(
        daily_agg["matched_predicted_daily_cnt"] + float(daily_q10), 0.0, None
    )
    daily_agg["matched_daily_interval_high"] = np.clip(
        daily_agg["matched_predicted_daily_cnt"] + float(daily_q90), 0.0, None
    )
    daily_agg["daily_interval_width"] = (
        daily_agg["matched_daily_interval_high"] - daily_agg["matched_daily_interval_low"]
    )

    has_obs = daily_agg["observed_hours"] > 0
    in_band = (
        daily_agg["actual_daily_cnt"] >= daily_agg["matched_daily_interval_low"]
    ) & (daily_agg["actual_daily_cnt"] <= daily_agg["matched_daily_interval_high"])
    if (~has_obs).any():
        daily_agg["in_daily_band"] = in_band.where(has_obs, other=np.nan)
    else:
        daily_agg["in_daily_band"] = in_band

    evaluable_days = daily_agg.loc[has_obs]
    cov_all_observed = (
        float(evaluable_days["in_daily_band"].astype(float).mean())
        if not evaluable_days.empty
        else float("nan")
    )
    complete_days = daily_agg.loc[daily_agg["observed_hours"] == 24]
    cov_complete_24h = (
        float(complete_days["in_daily_band"].astype(float).mean())
        if not complete_days.empty
        else cov_all_observed
    )
    mean_width_d = (
        float(evaluable_days["daily_interval_width"].mean())
        if not evaluable_days.empty
        else 0.0
    )
    return daily_agg, cov_all_observed, cov_complete_24h, mean_width_d


def _compute_simple_28d_hour_baseline(
    hourly_df: pd.DataFrame,
    test_dates: tuple[pd.Timestamp, ...],
) -> dict[str, Any]:
    """Compute a simple trailing 28-day observed same-hour average benchmark strictly < origin."""
    t0 = time.perf_counter()
    obs_df_all = hourly_df.loc[hourly_df["is_observed"] & hourly_df["cnt"].notna()]
    obs_lookup = obs_df_all[["timestamp", "cnt"]]
    frames: list[pd.DataFrame] = []

    for dt in test_dates:
        origin = pd.Timestamp(dt).normalize()
        win = obs_df_all.loc[
            (obs_df_all["timestamp"] < origin)
            & (obs_df_all["timestamp"] >= origin - pd.Timedelta(days=28))
        ]
        hr_means = win.groupby("hr")["cnt"].mean().to_dict()
        g_mean = float(win["cnt"].mean()) if not win.empty else 0.0
        ts_range = pd.date_range(origin, periods=24, freq="h")
        df_day = pd.DataFrame(
            {
                "timestamp": ts_range,
                "hr": ts_range.hour,
                "predicted_cnt": [max(0.0, float(hr_means.get(h, g_mean))) for h in ts_range.hour],
            }
        )
        frames.append(df_day.merge(obs_lookup, on="timestamp", how="inner"))

    all_df = pd.concat(frames, ignore_index=True)
    y_true = all_df["cnt"].to_numpy(dtype=float)
    y_pred = all_df["predicted_cnt"].to_numpy(dtype=float)
    elapsed = time.perf_counter() - t0
    return {
        "model_key": "simple_28d_hour_avg",
        "model": "28d Hourly Mean (Simple Benchmark)",
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "wape": round(compute_wape(y_true, y_pred), 4),
        "runtime_sec": round(elapsed, 3),
    }


def run_rolling_evaluation(
    models_dir: Path | None = None,
    outputs_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all four models day-by-day over the final 28 chronological test days."""
    total_t0 = time.perf_counter()
    m_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    o_dir = Path(outputs_dir) if outputs_dir is not None else OUTPUTS_DIR
    o_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((m_dir / "training_metadata.json").read_text(encoding="utf-8"))
    uncertainty_stats = json.loads((m_dir / "uncertainty_stats.json").read_text(encoding="utf-8"))

    model_paths = {
        "ml_hgb": m_dir / "ml_forecaster.joblib",
        "ml_rf": m_dir / "rf_forecaster.joblib",
        "classical_sar": m_dir / "classical_forecaster.joblib",
        "seasonal_naive": m_dir / "seasonal_naive.joblib",
    }
    models = {k: joblib.load(model_paths[k]) for k in ACTIVE_MODEL_KEYS}

    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holiday_dates = extract_observed_holidays(raw_df)
    splits = get_chronological_splits(hourly_df, test_days=TEST_DAYS, val_days=VAL_DAYS)

    actuals_df = hourly_df[["timestamp", "cnt_observed", "is_observed"]].copy()

    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    daily_frames: list[pd.DataFrame] = []
    hourly_err_rows: list[dict[str, Any]] = []
    segment_err_rows: list[dict[str, Any]] = []

    for model_key, model_obj in models.items():
        t_model_start = time.perf_counter()
        daily_forecasts: list[pd.DataFrame] = []

        for dt in splits.test_dates:
            origin = pd.Timestamp(dt).normalize()
            avail_history = hourly_df.loc[hourly_df["timestamp"] < origin]
            res = generate_24h_forecast(
                history_df=avail_history,
                forecast_origin=origin,
                model_key=model_key,
                model_obj=model_obj,
                holiday_dates=holiday_dates,
            )
            f_df = res.forecast_df[
                ["timestamp", "dteday", "hr", "dow", "is_weekend", "holiday", "workingday", "predicted_cnt"]
            ].copy()
            f_df["forecast_origin"] = origin.strftime("%Y-%m-%d %H:%M:%S")
            f_df["model_key"] = model_key
            f_df["model"] = MODEL_DISPLAY_NAMES[model_key]
            daily_forecasts.append(f_df)

        model_runtime = time.perf_counter() - t_model_start

        model_preds = pd.concat(daily_forecasts, ignore_index=True)
        model_preds = model_preds.merge(actuals_df, on="timestamp", how="left")
        model_preds = model_preds.rename(columns={"cnt_observed": "actual_cnt"})

        u_prof = uncertainty_stats["models"][model_key]
        model_preds["interval_low"] = np.clip(
            model_preds["predicted_cnt"]
            + model_preds["hr"].map(lambda h: u_prof["hourly_q10"][str(int(h))]),
            0.0,
            None,
        )
        model_preds["interval_high"] = np.clip(
            model_preds["predicted_cnt"]
            + model_preds["hr"].map(lambda h: u_prof["hourly_q90"][str(int(h))]),
            0.0,
            None,
        )
        model_preds["interval_width"] = model_preds["interval_high"] - model_preds["interval_low"]
        model_preds["residual"] = model_preds["actual_cnt"] - model_preds["predicted_cnt"]
        model_preds["abs_error"] = model_preds["residual"].abs()
        prediction_frames.append(model_preds)

        obs_df = model_preds.loc[model_preds["is_observed"].fillna(False)].copy()
        y_true = obs_df["actual_cnt"].to_numpy(dtype=float)
        y_pred = obs_df["predicted_cnt"].to_numpy(dtype=float)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(root_mean_squared_error(y_true, y_pred))
        wape = compute_wape(y_true, y_pred)

        in_band_h = (obs_df["actual_cnt"] >= obs_df["interval_low"]) & (
            obs_df["actual_cnt"] <= obs_df["interval_high"]
        )
        test_cov_h = float(in_band_h.mean())
        mean_width_h = float(obs_df["interval_width"].mean())

        daily_agg, test_cov_d, test_cov_d_complete, mean_width_d = evaluate_daily_interval_coverage(
            model_preds=model_preds,
            daily_q10=float(u_prof["daily_q10"]),
            daily_q90=float(u_prof["daily_q90"]),
            model_key=model_key,
            model_name=MODEL_DISPLAY_NAMES[model_key],
        )
        daily_frames.append(daily_agg)

        # Hourly breakdown
        for hr, grp in obs_df.groupby("hr"):
            yt = grp["actual_cnt"].to_numpy(dtype=float)
            yp = grp["predicted_cnt"].to_numpy(dtype=float)
            hourly_err_rows.append(
                {
                    "model_key": model_key,
                    "model": MODEL_DISPLAY_NAMES[model_key],
                    "hr": int(hr),
                    "mae": round(float(mean_absolute_error(yt, yp)), 2),
                    "rmse": round(float(root_mean_squared_error(yt, yp)), 2),
                    "mean_bias": round(float(np.mean(yp - yt)), 2),
                }
            )

        # Segment breakdown: Weekday vs Weekend, Holiday vs Ordinary Day
        for seg_type, col, mapping in [
            ("Day Type", "is_weekend", {0: "Weekday", 1: "Weekend"}),
            ("Calendar Status", "holiday", {0: "Ordinary Day", 1: "Public Holiday"}),
        ]:
            for val, label in mapping.items():
                sub = obs_df.loc[obs_df[col] == val]
                if sub.empty:
                    continue
                yt = sub["actual_cnt"].to_numpy(dtype=float)
                yp = sub["predicted_cnt"].to_numpy(dtype=float)
                segment_err_rows.append(
                    {
                        "model_key": model_key,
                        "model": MODEL_DISPLAY_NAMES[model_key],
                        "segment_type": seg_type,
                        "segment_value": label,
                        "n_hours": int(len(sub)),
                        "mae": round(float(mean_absolute_error(yt, yp)), 2),
                        "rmse": round(float(root_mean_squared_error(yt, yp)), 2),
                        "wape": round(compute_wape(yt, yp), 4),
                    }
                )

        sel_info = metadata["selected_models"][model_key]
        metric_rows.append(
            {
                "model_key": model_key,
                "model": MODEL_DISPLAY_NAMES[model_key],
                "val_mae": round(float(u_prof["val_mae"]), 2),
                "val_rmse": round(float(u_prof["val_rmse"]), 2),
                "val_wape": round(float(u_prof["val_wape"]), 4),
                "val_empirical_80pct_coverage": round(float(u_prof["val_empirical_80pct_coverage"]), 4),
                "val_daily_80pct_coverage": round(float(u_prof["val_daily_80pct_coverage"]), 4),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "wape": round(wape, 4),
                "runtime_sec": round(model_runtime, 3),
                "selected_parameters": json.dumps(sel_info["params"], sort_keys=True),
                "n_forecast_hours": int(len(model_preds)),
                "n_observed_hours": int(len(obs_df)),
                "test_empirical_80pct_coverage": round(test_cov_h, 4),
                "test_mean_hourly_width": round(mean_width_h, 1),
                "test_daily_80pct_coverage": round(test_cov_d, 4),
                "test_complete_24h_daily_coverage": round(test_cov_d_complete, 4),
                "test_mean_daily_width": round(mean_width_d, 1),
                "is_best_model": False,
            }
        )

    total_runtime = time.perf_counter() - total_t0

    metrics_df = pd.DataFrame(metric_rows).sort_values("rmse").reset_index(drop=True)
    # Selection based on validation RMSE (never selected on test metrics!)
    best_val_idx = int(metrics_df["val_rmse"].idxmin())
    metrics_df.loc[best_val_idx, "is_best_model"] = True
    metrics_df["total_evaluation_runtime_sec"] = round(total_runtime, 3)

    # Simple baseline comparison table
    simple_bench = _compute_simple_28d_hour_baseline(hourly_df, splits.test_dates)
    baseline_rows = metrics_df[["model_key", "model", "mae", "rmse", "wape", "runtime_sec"]].to_dict("records")
    baseline_rows.append(simple_bench)

    all_preds_df = pd.concat(prediction_frames, ignore_index=True)
    daily_preds_df = pd.concat(daily_frames, ignore_index=True)

    metrics_df.to_csv(o_dir / "model_metrics.csv", index=False)
    all_preds_df.to_csv(o_dir / "predictions.csv", index=False)
    daily_preds_df.to_csv(o_dir / "daily_predictions.csv", index=False)
    pd.DataFrame(hourly_err_rows).to_csv(o_dir / "error_by_hour.csv", index=False)
    pd.DataFrame(segment_err_rows).to_csv(o_dir / "error_by_segment.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(o_dir / "baseline_comparison.csv", index=False)

    best_row = metrics_df.loc[metrics_df["is_best_model"]].iloc[0]
    eval_summary = {
        "artifact_version": ARTIFACT_VERSION,
        "test_start": splits.test_start_date.strftime("%Y-%m-%d"),
        "test_end": splits.test_end_date.strftime("%Y-%m-%d"),
        "test_days": len(splits.test_dates),
        "best_model_key": str(best_row["model_key"]),
        "best_model_name": str(best_row["model"]),
        "total_evaluation_runtime_sec": round(total_runtime, 3),
        "selection_rationale": (
            "Selected based on the lowest chronological validation RMSE. "
            "Final test metrics are reported separately and were not used for model selection."
        ),
        "daily_interval_note": (
            "Daily interval coverage (in_daily_band) compares actual_daily_cnt against "
            "matched_daily_interval_low/high computed from matched_predicted_daily_cnt "
            "(summed over observed hours only), while predicted_daily_cnt preserves the full "
            "24-hour forecast total for operational display."
        ),
    }
    (o_dir / "evaluation_summary.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )
    logger.info("Rolling 28-day evaluation completed in %.2fs.", total_runtime)
    print(metrics_df[["model", "val_rmse", "mae", "rmse", "wape", "runtime_sec", "is_best_model"]].to_string(index=False))
    return metrics_df, all_preds_df


if __name__ == "__main__":
    run_rolling_evaluation()
